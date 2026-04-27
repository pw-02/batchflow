"""
Benchmark: coordinator Hot Path

This script microbenchmarks the coordinator service hot path in-process,
without gRPC, to isolate where coordinator overhead comes from.

It focuses on the core operations inside get_next_batch():

- store.get_job(...)
- store.note_get_next_batch_call(...)
- store.get_batch_spec(...)
- scheduler.resolve_batch_handle(...)
- total get_next_batch hot-path time

Why this exists
---------------
End-to-end runs mix together:
- coordinator logic
- gRPC / protobuf overhead
- worker execution
- trainer polling
- local CPU contention

This benchmark removes all of that and answers:

    "How expensive is the coordinator's own hot path?"

Benchmark cases
---------------
1. READY case
   The next batch is already materialized and has a ready handle.

2. PENDING case
   The next batch exists in the planned window but is not yet ready.

3. MAINTAIN case
   Benchmarks the coordinator background maintenance pass separately.

What to look for
----------------
If READY hot-path time is already large, the coordinator itself is too heavy.
If READY is cheap but end-to-end coordinator wait is large, the issue is likely:
- gRPC overhead
- repeated polling
- waiting for worker materialization
- local contention

This is intended as a low-level diagnostic tool for optimizing
BatchFlow coordinator performance.
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from typing import Any

from batchflow.common.models import (
    BatchHandle,
    CacheEntry,
    CacheStatus,
    DeliveryMode,
    StorageClass,
)
from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_demo_manifest

from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import (
    GetNextBatchRequest,
    OpenJobRequest,
    coordinatorService,
)
from batchflow.coordinator.store import coordinatorStore


@dataclass
class HotPathTiming:
    get_job_time_sec: float
    note_call_time_sec: float
    get_spec_time_sec: float
    resolve_handle_time_sec: float
    total_time_sec: float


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


def _build_service(
    *,
    lookahead_default: int,
    lookahead_candidate_window: int,
    ready_ahead_target: int,
) -> tuple[coordinatorService, coordinatorStore]:
    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=lookahead_default)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=lookahead_candidate_window,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=ready_ahead_target,
        )
    )
    service = coordinatorService(
        store=store,
        batch_coordinator=batch_coordinator,
        scheduler=scheduler,
    )
    return service, store


def _open_demo_job(
    *,
    service: coordinatorService,
    store: coordinatorStore,
    dataset_id: str,
    dataset_version: str,
    pipeline_id: str,
    pipeline_version: str,
    num_shards: int,
    records_per_shard: int,
    batch_size: int,
    lookahead_batches: int,
    shuffle: bool,
    seed: int,
) -> str:
    manifest = build_demo_manifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        num_shards=num_shards,
        records_per_shard=records_per_shard,
        source_prefix="memory://demo",
    )
    service.register_dataset(manifest)

    open_resp = service.open_job(
        OpenJobRequest(
            job_id="",
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            pipeline_id=pipeline_id,
            pipeline_version=pipeline_version,
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=batch_size,
            drop_last=False,
            shuffle=shuffle,
            seed=seed,
            lookahead_batches=lookahead_batches,
            metadata={},
        )
    )
    return open_resp.job_id

def _prime_ready_next_batch(
    *,
    service: coordinatorService,
    store: coordinatorStore,
    job_id: str,
) -> None:
    job = store.get_job(job_id)
    spec = store.get_batch_spec(job_id, job.cursor.next_batch_index)
    if spec is None:
        service._maintain_job(job_id)
        spec = store.get_batch_spec(job_id, job.cursor.next_batch_index)
    if spec is None:
        raise RuntimeError("could not find next batch spec to prime")

    entry = CacheEntry(
        cache_key=spec.cache_key,
        status=CacheStatus.READY,
        storage_class=StorageClass.TRANSIENT,
        location="grpc://127.0.0.1:60061",
        size_bytes=1024,
        worker_id="bench-worker",
        expires_at_ms=0,
        metadata={
            "fetch_host": "127.0.0.1",
            "fetch_port": "60061",
            "fetch_key": spec.batch_id,
            "payload_format": "json_rows_v1",
        },
    )
    handle = service.scheduler.build_ready_handle(spec=spec, entry=entry)
    store.put_cache_entry(entry)
    store.put_batch_handle(spec.batch_id, handle)

def _prime_pending_next_batch(
    *,
    service: coordinatorService,
    store: coordinatorStore,
    job_id: str,
) -> None:
    service._maintain_job(job_id)
    job = store.get_job(job_id)
    spec = store.get_batch_spec(job_id, job.cursor.next_batch_index)
    if spec is None:
        raise RuntimeError("could not find next batch spec to leave pending")

    store.delete_batch_handle(spec.batch_id)
    store.delete_cache_entry(spec.cache_key)


def _time_get_next_batch_hot_path(
    *,
    service: coordinatorService,
    store: coordinatorStore,
    job_id: str,
) -> HotPathTiming:
    req = GetNextBatchRequest(job_id=job_id)

    total_start = time.perf_counter()

    t0 = time.perf_counter()
    job = store.get_job(req.job_id)
    get_job_time_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    store.note_get_next_batch_call(req.job_id)
    note_call_time_sec = time.perf_counter() - t1

    t2 = time.perf_counter()
    spec = store.get_batch_spec(job.job_id, job.cursor.next_batch_index)
    get_spec_time_sec = time.perf_counter() - t2

    t3 = time.perf_counter()
    if spec is None:
        handle = BatchHandle(
            batch_id="",
            cache_key="",
            delivery_mode=DeliveryMode.FAILED,
            location="",
            metadata={"reason": "no more planned batches"},
        )
    else:
        handle = service.scheduler.resolve_batch_handle(spec, store)
    resolve_handle_time_sec = time.perf_counter() - t3

    _ = handle
    total_time_sec = time.perf_counter() - total_start

    return HotPathTiming(
        get_job_time_sec=get_job_time_sec,
        note_call_time_sec=note_call_time_sec,
        get_spec_time_sec=get_spec_time_sec,
        resolve_handle_time_sec=resolve_handle_time_sec,
        total_time_sec=total_time_sec,
    )


def _benchmark_ready_case(
    *,
    iterations: int,
    warmup_iterations: int,
    batch_size: int,
    lookahead_batches: int,
    lookahead_default: int,
    lookahead_candidate_window: int,
    ready_ahead_target: int,
) -> dict[str, list[float]]:
    service, store = _build_service(
        lookahead_default=lookahead_default,
        lookahead_candidate_window=lookahead_candidate_window,
        ready_ahead_target=ready_ahead_target,
    )

    try:
        job_id = _open_demo_job(
            service=service,
            store=store,
            dataset_id="coordinator-bench-dataset",
            dataset_version="v1",
            pipeline_id="coordinator-bench-pipeline",
            pipeline_version="v1",
            num_shards=8,
            records_per_shard=64,
            batch_size=batch_size,
            lookahead_batches=lookahead_batches,
            shuffle=True,
            seed=123,
        )

        _prime_ready_next_batch(service=service, store=store, job_id=job_id)

        out = {
            "get_job_time_sec": [],
            "note_call_time_sec": [],
            "get_spec_time_sec": [],
            "resolve_handle_time_sec": [],
            "total_time_sec": [],
        }

        for i in range(warmup_iterations + iterations):
            timing = _time_get_next_batch_hot_path(
                service=service,
                store=store,
                job_id=job_id,
            )
            if i >= warmup_iterations:
                out["get_job_time_sec"].append(timing.get_job_time_sec)
                out["note_call_time_sec"].append(timing.note_call_time_sec)
                out["get_spec_time_sec"].append(timing.get_spec_time_sec)
                out["resolve_handle_time_sec"].append(timing.resolve_handle_time_sec)
                out["total_time_sec"].append(timing.total_time_sec)

        return out
    finally:
        service.shutdown()


def _benchmark_pending_case(
    *,
    iterations: int,
    warmup_iterations: int,
    batch_size: int,
    lookahead_batches: int,
    lookahead_default: int,
    lookahead_candidate_window: int,
    ready_ahead_target: int,
) -> dict[str, list[float]]:
    service, store = _build_service(
        lookahead_default=lookahead_default,
        lookahead_candidate_window=lookahead_candidate_window,
        ready_ahead_target=ready_ahead_target,
    )

    try:
        job_id = _open_demo_job(
            service=service,
            store=store,
            dataset_id="coordinator-bench-dataset",
            dataset_version="v1",
            pipeline_id="coordinator-bench-pipeline",
            pipeline_version="v1",
            num_shards=8,
            records_per_shard=64,
            batch_size=batch_size,
            lookahead_batches=lookahead_batches,
            shuffle=True,
            seed=123,
        )

        _prime_pending_next_batch(service=service, store=store, job_id=job_id)

        out = {
            "get_job_time_sec": [],
            "note_call_time_sec": [],
            "get_spec_time_sec": [],
            "resolve_handle_time_sec": [],
            "total_time_sec": [],
        }

        for i in range(warmup_iterations + iterations):
            timing = _time_get_next_batch_hot_path(
                service=service,
                store=store,
                job_id=job_id,
            )
            if i >= warmup_iterations:
                out["get_job_time_sec"].append(timing.get_job_time_sec)
                out["note_call_time_sec"].append(timing.note_call_time_sec)
                out["get_spec_time_sec"].append(timing.get_spec_time_sec)
                out["resolve_handle_time_sec"].append(timing.resolve_handle_time_sec)
                out["total_time_sec"].append(timing.total_time_sec)

        return out
    finally:
        service.shutdown()


def _benchmark_maintain_case(
    *,
    iterations: int,
    warmup_iterations: int,
    batch_size: int,
    lookahead_batches: int,
    lookahead_default: int,
    lookahead_candidate_window: int,
    ready_ahead_target: int,
) -> list[float]:
    service, store = _build_service(
        lookahead_default=lookahead_default,
        lookahead_candidate_window=lookahead_candidate_window,
        ready_ahead_target=ready_ahead_target,
    )

    try:
        job_id = _open_demo_job(
            service=service,
            store=store,
            dataset_id="coordinator-bench-dataset",
            dataset_version="v1",
            pipeline_id="coordinator-bench-pipeline",
            pipeline_version="v1",
            num_shards=8,
            records_per_shard=64,
            batch_size=batch_size,
            lookahead_batches=lookahead_batches,
            shuffle=True,
            seed=123,
        )

        timings: list[float] = []
        for i in range(warmup_iterations + iterations):
            t0 = time.perf_counter()
            service._maintain_job(job_id)
            dt = time.perf_counter() - t0
            if i >= warmup_iterations:
                timings.append(dt)

        return timings
    finally:
        service.shutdown()


def _print_case_report(case_name: str, stats: dict[str, list[float]]) -> None:
    print()
    print(f"=== {case_name} ===")
    print(_format_stats("get_job_time_sec", stats["get_job_time_sec"]))
    print(_format_stats("note_call_time_sec", stats["note_call_time_sec"]))
    print(_format_stats("get_spec_time_sec", stats["get_spec_time_sec"]))
    print(_format_stats("resolve_handle_time_sec", stats["resolve_handle_time_sec"]))
    print(_format_stats("total_time_sec", stats["total_time_sec"]))

    if stats["total_time_sec"]:
        total_mean = statistics.mean(stats["total_time_sec"])
        if total_mean > 0:
            print("=== mean component shares ===")
            print(f"get_job_share={statistics.mean(stats['get_job_time_sec']) / total_mean:.3f}")
            print(f"note_call_share={statistics.mean(stats['note_call_time_sec']) / total_mean:.3f}")
            print(f"get_spec_share={statistics.mean(stats['get_spec_time_sec']) / total_mean:.3f}")
            print(f"resolve_handle_share={statistics.mean(stats['resolve_handle_time_sec']) / total_mean:.3f}")


def main(args: Any) -> None:
    print("=== benchmark config ===")
    print(f"iterations={args.iterations}")
    print(f"warmup_iterations={args.warmup_iterations}")
    print(f"batch_size={args.batch_size}")
    print(f"lookahead_batches={args.lookahead_batches}")
    print(f"lookahead_default={args.lookahead_default}")
    print(f"lookahead_candidate_window={args.lookahead_candidate_window}")
    print(f"ready_ahead_target={args.ready_ahead_target}")
    print(f"run_ready_case={args.run_ready_case}")
    print(f"run_pending_case={args.run_pending_case}")
    print(f"run_maintain_case={args.run_maintain_case}")

    if args.run_ready_case:
        ready_stats = _benchmark_ready_case(
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
            batch_size=args.batch_size,
            lookahead_batches=args.lookahead_batches,
            lookahead_default=args.lookahead_default,
            lookahead_candidate_window=args.lookahead_candidate_window,
            ready_ahead_target=args.ready_ahead_target,
        )
        _print_case_report("READY CASE", ready_stats)

    if args.run_pending_case:
        pending_stats = _benchmark_pending_case(
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
            batch_size=args.batch_size,
            lookahead_batches=args.lookahead_batches,
            lookahead_default=args.lookahead_default,
            lookahead_candidate_window=args.lookahead_candidate_window,
            ready_ahead_target=args.ready_ahead_target,
        )
        _print_case_report("PENDING CASE", pending_stats)

    if args.run_maintain_case:
        maintain_timings = _benchmark_maintain_case(
            iterations=args.iterations,
            warmup_iterations=args.warmup_iterations,
            batch_size=args.batch_size,
            lookahead_batches=args.lookahead_batches,
            lookahead_default=args.lookahead_default,
            lookahead_candidate_window=args.lookahead_candidate_window,
            ready_ahead_target=args.ready_ahead_target,
        )
        print()
        print("=== MAINTAIN CASE ===")
        print(_format_stats("maintain_job_time_sec", maintain_timings))


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # VS Code / debug defaults
        class Args:
            iterations = 1000
            warmup_iterations = 100

            batch_size = 16
            lookahead_batches = 32
            lookahead_default = 32
            lookahead_candidate_window = 8
            ready_ahead_target = 8

            run_ready_case = True
            run_pending_case = True
            run_maintain_case = True

        args = Args()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--iterations", type=int, default=1000)
        parser.add_argument("--warmup-iterations", type=int, default=100)

        parser.add_argument("--batch-size", type=int, default=16)
        parser.add_argument("--lookahead-batches", type=int, default=32)
        parser.add_argument("--lookahead-default", type=int, default=32)
        parser.add_argument("--lookahead-candidate-window", type=int, default=8)
        parser.add_argument("--ready-ahead-target", type=int, default=8)

        parser.add_argument("--run-ready-case", action="store_true")
        parser.add_argument("--run-pending-case", action="store_true")
        parser.add_argument("--run-maintain-case", action="store_true")
        args = parser.parse_args()

        if not (args.run_ready_case or args.run_pending_case or args.run_maintain_case):
            args.run_ready_case = True
            args.run_pending_case = True
            args.run_maintain_case = True

    main(args)