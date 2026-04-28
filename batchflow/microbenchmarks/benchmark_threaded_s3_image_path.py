"""
Benchmark: BatchFlow Worker Image Materialization Path with Threaded S3 Fetch

This script isolates and benchmarks the core image-processing path used by
BatchFlow workers when materializing image batches from S3, with optional
threaded per-sample S3 reads.

Purpose
-------
The goal is to measure the cost of each stage involved in building a batch,
independent of the full BatchFlow system (coordinator, gRPC, trainer, etc.).
This helps identify true bottlenecks in the worker pipeline and evaluate
whether overlapping S3 reads with a thread pool improves throughput.

What is measured
----------------
For each batch, the script records:

- S3 I/O time (read_s3_bytes)
- Image decode time (PIL.Image.open)
- Transform time (torchvision / custom transforms)
- Batch stacking time (torch.stack)
- Serialization time (torch.save)
- Total batch materialization time

It also records lightweight resource metrics during each benchmark run:

- process CPU percent (raw, can exceed 100 on multicore machines)
- process CPU percent normalized by logical CPU count
- system CPU percent
- process RSS memory (MB)

All per-sample timings are aggregated to batch-level metrics.

Why this exists
---------------
In full end-to-end runs, performance can be affected by:
- CPU contention (multiple processes/threads)
- gRPC communication
- coordinator scheduling
- trainer-side backpressure

This benchmark removes those factors and focuses purely on:
    "How fast can a worker build a batch?"

It also lets you compare:
- sequential S3 fetch (s3_fetch_threads=1)
- threaded S3 fetch (s3_fetch_threads > 1)
- isolated execution vs simulated CPU contention

Key insight
-----------
This benchmark helps determine whether worker slowness comes from:
- S3 fetch latency
- image decode / transform cost
- batch stacking / serialization
- or contention on the local machine

It is intended as a low-level diagnostic tool for optimizing
BatchFlow data loading performance.
"""

from __future__ import annotations

import argparse
import io
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import torch
from PIL import Image

from batchflow.common.s3io import read_s3_bytes
from batchflow.common.transforms import build_image_transform
from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest

try:
    import psutil
except Exception:
    psutil = None


@dataclass
class BatchTiming:
    sample_io_time_sec_sum: float
    sample_decode_time_sec_sum: float
    sample_transform_time_sec_sum: float
    stack_time_sec: float
    serialize_time_sec: float
    batch_total_time_sec: float
    batch_size: int
    payload_bytes: int


@dataclass
class ResourceSummary:
    avg_process_cpu_percent_raw: float
    avg_process_cpu_percent_normalized: float
    avg_system_cpu_percent: float
    avg_rss_mb: float
    resource_samples: float


class ResourceMonitor:
    """
    Lightweight background sampler for process/system CPU and process RSS.
    """

    def __init__(self, *, sample_interval_seconds: float = 0.25) -> None:
        self.sample_interval_seconds = sample_interval_seconds
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self._samples = 0
        self._process_cpu_percent_raw_sum = 0.0
        self._process_cpu_percent_normalized_sum = 0.0
        self._system_cpu_percent_sum = 0.0
        self._rss_mb_sum = 0.0

        self._process = psutil.Process() if psutil is not None else None
        self._logical_cpu_count = psutil.cpu_count(logical=True) if psutil is not None else 1

    def start(self) -> None:
        if self._process is not None:
            self._process.cpu_percent(interval=None)
        if psutil is not None:
            psutil.cpu_percent(interval=None)

        self._thread = threading.Thread(
            target=self._run,
            name="benchmark-resource-monitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> ResourceSummary:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)

        with self._lock:
            return ResourceSummary(
                avg_process_cpu_percent_raw=self._safe_avg(
                    self._process_cpu_percent_raw_sum, self._samples
                ),
                avg_process_cpu_percent_normalized=self._safe_avg(
                    self._process_cpu_percent_normalized_sum, self._samples
                ),
                avg_system_cpu_percent=self._safe_avg(
                    self._system_cpu_percent_sum, self._samples
                ),
                avg_rss_mb=self._safe_avg(self._rss_mb_sum, self._samples),
                resource_samples=float(self._samples),
            )

    def _safe_avg(self, total: float, count: int) -> float:
        if count <= 0:
            return 0.0
        return float(total / count)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._sample_once()
            except Exception:
                pass
            time.sleep(self.sample_interval_seconds)

    def _sample_once(self) -> None:
        process_cpu_percent_raw = 0.0
        process_cpu_percent_normalized = 0.0
        system_cpu_percent = 0.0
        rss_mb = 0.0

        if self._process is not None and psutil is not None:
            process_cpu_percent_raw = float(self._process.cpu_percent(interval=None))
            denom = float(max(1, self._logical_cpu_count))
            process_cpu_percent_normalized = process_cpu_percent_raw / denom
            system_cpu_percent = float(psutil.cpu_percent(interval=None))
            rss_mb = float(self._process.memory_info().rss) / (1024.0 * 1024.0)

        with self._lock:
            self._samples += 1
            self._process_cpu_percent_raw_sum += process_cpu_percent_raw
            self._process_cpu_percent_normalized_sum += process_cpu_percent_normalized
            self._system_cpu_percent_sum += system_cpu_percent
            self._rss_mb_sum += rss_mb


def _load_sample_uris(
    *,
    dataset_id: str,
    dataset_version: str,
    prefix_uri: str,
    split: str,
    region_name: str | None,
    max_samples: int,
) -> list[tuple[str, int, str]]:
    manifest = build_s3_imagefolder_manifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        prefix_uri=prefix_uri,
        split=split,
        region_name=region_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
    )

    out: list[tuple[str, int, str]] = []
    for sample in manifest.samples[:max_samples]:
        label = int(sample.metadata.get("label", 0))
        class_name = str(sample.metadata.get("class_name", ""))
        out.append((sample.source_uri, label, class_name))
    return out


def _make_batches(
    samples: list[tuple[str, int, str]],
    batch_size: int,
    num_batches: int,
) -> list[list[tuple[str, int, str]]]:
    if len(samples) < batch_size:
        raise ValueError(
            f"not enough samples ({len(samples)}) for batch_size={batch_size}"
        )

    batches: list[list[tuple[str, int, str]]] = []
    cursor = 0
    for _ in range(num_batches):
        if cursor + batch_size > len(samples):
            cursor = 0
        batches.append(samples[cursor : cursor + batch_size])
        cursor += batch_size
    return batches


def _cpu_burn(stop_event: threading.Event) -> None:
    x = 1.000001
    while not stop_event.is_set():
        x = x * 1.0000001
        if x > 1000:
            x = 1.000001


def _fetch_one(
    sample: tuple[str, int, str],
    *,
    region_name: Optional[str],
) -> tuple[tuple[str, int, str], bytes, float]:
    uri, label, class_name = sample

    io_start = time.perf_counter()
    raw = read_s3_bytes(uri, region_name=region_name)
    io_time_sec = time.perf_counter() - io_start

    return (uri, label, class_name), raw, io_time_sec


def _materialize_batch_binary_threaded(
    *,
    batch_samples: list[tuple[str, int, str]],
    transform_name: str,
    delay_ms: float,
    region_name: str | None,
    s3_fetch_threads: int,
) -> tuple[BatchTiming, bytes]:
    transform = build_image_transform(transform_name, delay_ms=delay_ms)

    images: list[torch.Tensor] = []
    labels: list[int] = []
    class_names: list[str] = []
    source_uris: list[str] = []

    io_times: list[float] = []
    decode_times: list[float] = []
    transform_times: list[float] = []

    batch_start = time.perf_counter()

    if s3_fetch_threads <= 1:
        fetched = [
            _fetch_one(sample, region_name=region_name)
            for sample in batch_samples
        ]
    else:
        with ThreadPoolExecutor(max_workers=s3_fetch_threads) as executor:
            fetched = list(
                executor.map(
                    lambda s: _fetch_one(s, region_name=region_name),
                    batch_samples,
                )
            )

    for (uri, label, class_name), raw, io_time_sec in fetched:
        decode_start = time.perf_counter()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        decode_time_sec = time.perf_counter() - decode_start

        transform_start = time.perf_counter()
        image_tensor = transform(image)
        transform_time_sec = time.perf_counter() - transform_start

        images.append(image_tensor)
        labels.append(label)
        class_names.append(class_name)
        source_uris.append(uri)

        io_times.append(io_time_sec)
        decode_times.append(decode_time_sec)
        transform_times.append(transform_time_sec)

    stack_start = time.perf_counter()
    image_batch = torch.stack(images, dim=0)
    label_batch = torch.tensor(labels, dtype=torch.long)
    stack_time_sec = time.perf_counter() - stack_start

    payload = {
        "image": image_batch,
        "label": label_batch,
        "class_name": class_names,
        "source_uri": source_uris,
        "worker_io_time_sec": torch.tensor(io_times, dtype=torch.float32),
        "worker_decode_time_sec": torch.tensor(decode_times, dtype=torch.float32),
        "worker_transform_time_sec": torch.tensor(transform_times, dtype=torch.float32),
        "batch_size": len(images),
    }

    serialize_start = time.perf_counter()
    buf = io.BytesIO()
    torch.save(payload, buf)
    payload_bytes = buf.tell()
    payload_blob = buf.getvalue()
    serialize_time_sec = time.perf_counter() - serialize_start

    batch_total_time_sec = time.perf_counter() - batch_start

    return (
        BatchTiming(
            sample_io_time_sec_sum=sum(io_times),
            sample_decode_time_sec_sum=sum(decode_times),
            sample_transform_time_sec_sum=sum(transform_times),
            stack_time_sec=stack_time_sec,
            serialize_time_sec=serialize_time_sec,
            batch_total_time_sec=batch_total_time_sec,
            batch_size=len(images),
            payload_bytes=payload_bytes,
        ),
        payload_blob,
    )


def _format_stats(name: str, values: list[float]) -> str:
    if not values:
        return f"{name}: n=0"
    return (
        f"{name}: "
        f"mean={statistics.mean(values):.6f}s "
        f"median={statistics.median(values):.6f}s "
        f"min={min(values):.6f}s "
        f"max={max(values):.6f}s"
    )


def _format_int_stats(name: str, values: list[int]) -> str:
    if not values:
        return f"{name}: n=0"
    return (
        f"{name}: "
        f"mean={statistics.mean(values):.1f} "
        f"median={statistics.median(values):.1f} "
        f"min={min(values)} "
        f"max={max(values)}"
    )


def _run_benchmark(
    *,
    batches: list[list[tuple[str, int, str]]],
    transform_name: str,
    delay_ms: float,
    region_name: str | None,
    s3_fetch_threads: int,
    warmup_batches: int,
) -> tuple[list[BatchTiming], ResourceSummary]:
    resource_monitor = ResourceMonitor(sample_interval_seconds=0.25)
    resource_monitor.start()

    timings: list[BatchTiming] = []
    try:
        for i, batch in enumerate(batches):
            timing, _payload = _materialize_batch_binary_threaded(
                batch_samples=batch,
                transform_name=transform_name,
                delay_ms=delay_ms,
                region_name=region_name,
                s3_fetch_threads=s3_fetch_threads,
            )
            if i >= warmup_batches:
                timings.append(timing)
    finally:
        resource_summary = resource_monitor.stop()

    return timings, resource_summary


def _print_report(
    *,
    label: str,
    timings: list[BatchTiming],
    resource_summary: ResourceSummary,
) -> None:
    io_vals = [t.sample_io_time_sec_sum for t in timings]
    decode_vals = [t.sample_decode_time_sec_sum for t in timings]
    transform_vals = [t.sample_transform_time_sec_sum for t in timings]
    stack_vals = [t.stack_time_sec for t in timings]
    serialize_vals = [t.serialize_time_sec for t in timings]
    total_vals = [t.batch_total_time_sec for t in timings]
    payload_vals = [t.payload_bytes for t in timings]

    print()
    print(f"=== {label} ===")
    print(_format_stats("sample_io_time_sec_sum", io_vals))
    print(_format_stats("sample_decode_time_sec_sum", decode_vals))
    print(_format_stats("sample_transform_time_sec_sum", transform_vals))
    print(_format_stats("stack_time_sec", stack_vals))
    print(_format_stats("serialize_time_sec", serialize_vals))
    print(_format_stats("batch_total_time_sec", total_vals))
    print(_format_int_stats("payload_bytes", payload_vals))

    print("=== resource summary ===")
    print(f"avg_process_cpu_percent_raw={resource_summary.avg_process_cpu_percent_raw:.3f}")
    print(
        "avg_process_cpu_percent_normalized="
        f"{resource_summary.avg_process_cpu_percent_normalized:.3f}"
    )
    print(f"avg_system_cpu_percent={resource_summary.avg_system_cpu_percent:.3f}")
    print(f"avg_rss_mb={resource_summary.avg_rss_mb:.3f}")
    print(f"resource_samples={resource_summary.resource_samples:.1f}")

    if timings:
        mean_total = statistics.mean(total_vals)
        mean_io = statistics.mean(io_vals)
        mean_decode = statistics.mean(decode_vals)
        mean_transform = statistics.mean(transform_vals)
        mean_stack = statistics.mean(stack_vals)
        mean_serialize = statistics.mean(serialize_vals)

        print("=== mean component shares ===")
        if mean_total > 0:
            print(f"io_share={mean_io / mean_total:.3f}")
            print(f"decode_share={mean_decode / mean_total:.3f}")
            print(f"transform_share={mean_transform / mean_total:.3f}")
            print(f"stack_share={mean_stack / mean_total:.3f}")
            print(f"serialize_share={mean_serialize / mean_total:.3f}")


def main(args) -> None:
    samples = _load_sample_uris(
        dataset_id=args.dataset_id,
        dataset_version=args.dataset_version,
        prefix_uri=args.prefix_uri,
        split=args.split,
        region_name=args.region_name,
        max_samples=args.max_samples,
    )
    batches = _make_batches(
        samples,
        args.batch_size,
        args.num_batches + args.warmup_batches,
    )

    stop_event = threading.Event()
    burn_threads: list[threading.Thread] = []
    for _ in range(args.cpu_burn_threads):
        t = threading.Thread(target=_cpu_burn, args=(stop_event,), daemon=True)
        t.start()
        burn_threads.append(t)

    try:
        print("=== benchmark config ===")
        print(f"transform_name={args.transform_name}")
        print(f"delay_ms={args.delay_ms}")
        print(f"batch_size={args.batch_size}")
        print(f"num_batches={args.num_batches}")
        print(f"cpu_burn_threads={args.cpu_burn_threads}")
        print(f"thread_options={args.thread_options}")

        all_results: dict[int, tuple[list[BatchTiming], ResourceSummary]] = {}
        for s3_fetch_threads in args.thread_options:
            timings, resource_summary = _run_benchmark(
                batches=batches,
                transform_name=args.transform_name,
                delay_ms=args.delay_ms,
                region_name=args.region_name,
                s3_fetch_threads=s3_fetch_threads,
                warmup_batches=args.warmup_batches,
            )
            all_results[s3_fetch_threads] = (timings, resource_summary)
            _print_report(
                label=f"s3_fetch_threads={s3_fetch_threads}",
                timings=timings,
                resource_summary=resource_summary,
            )

        if 1 in all_results:
            baseline_mean = statistics.mean(
                t.batch_total_time_sec for t in all_results[1][0]
            )
            print()
            print("=== relative speedups vs s3_fetch_threads=1 ===")
            for s3_fetch_threads, (timings, _resource_summary) in all_results.items():
                mean_total = statistics.mean(t.batch_total_time_sec for t in timings)
                speedup = baseline_mean / mean_total if mean_total > 0 else 0.0
                print(
                    f"s3_fetch_threads={s3_fetch_threads} "
                    f"mean_batch_total={mean_total:.6f}s "
                    f"speedup_vs_1={speedup:.3f}x"
                )

    finally:
        stop_event.set()
        for t in burn_threads:
            t.join(timeout=1.0)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # VS Code / debug mode defaults
        class Args:
            dataset_id = "cifar10-s3"
            dataset_version = "v1"
            prefix_uri = "s3://sdl-cifar10"
            split = "train"
            region_name = "us-west-2"

            transform_name = "resize_224_uint8"
            delay_ms = 0.0

            batch_size = 4
            num_batches = 10
            max_samples = 64
            warmup_batches = 2

            cpu_burn_threads = 2
            thread_options = [1, 2, 4]

        args = Args()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset-id", default="cifar10-s3")
        parser.add_argument("--dataset-version", default="v1")
        parser.add_argument("--prefix-uri", default="s3://sdl-cifar10")
        parser.add_argument("--split", default="train")
        parser.add_argument("--region-name", default="us-west-2")
        parser.add_argument("--transform-name", default="resize_224_uint8")
        parser.add_argument("--delay-ms", type=float, default=0.0)
        parser.add_argument("--batch-size", type=int, default=4)
        parser.add_argument("--num-batches", type=int, default=10)
        parser.add_argument("--max-samples", type=int, default=64)
        parser.add_argument("--warmup-batches", type=int, default=2)
        parser.add_argument("--cpu-burn-threads", type=int, default=0)
        parser.add_argument(
            "--thread-options",
            type=int,
            nargs="+",
            default=[1, 2, 4],
            help="List of S3 thread counts to benchmark",
        )
        args = parser.parse_args()

    main(args)