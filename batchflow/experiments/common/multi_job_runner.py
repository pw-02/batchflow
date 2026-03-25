from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import torch
from torch import nn

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from batchflow.common.utils import ResourceMonitor, SmoothedMeter
from batchflow.experiments.common.metrics import (
    avg,
    build_data_bottleneck_metrics,
    throughput_from_rows,
)
from batchflow.experiments.common.model_zoo import prepare_model_images
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker

LOGGER = logging.getLogger("batchflow.experiments.multi_job_runner")


@dataclass(frozen=True)
class JobRunResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass
class BatchFlowRuntime:
    planner_service: PlannerService
    planner_server: Any
    workers: list[Any]
    store: PlannerStore
    cache_root: Path

    def shutdown(self) -> None:
        for worker in self.workers:
            try:
                worker.stop()
            except Exception:
                LOGGER.exception("failed to stop worker")

        try:
            self.planner_service.shutdown()
        except Exception:
            LOGGER.exception("failed to shutdown planner service")

        try:
            self.planner_server.stop(0)
        except Exception:
            LOGGER.exception("failed to stop planner server")

        if self.cache_root.exists():
            shutil.rmtree(self.cache_root, ignore_errors=True)


class JobThread(threading.Thread):
    def __init__(
        self,
        *,
        target: Callable[..., JobRunResult],
        kwargs: dict[str, Any],
        name: str,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self._target = target
        self._kwargs = kwargs
        self.result: Optional[JobRunResult] = None
        self.error: Optional[BaseException] = None

    def run(self) -> None:
        try:
            self.result = self._target(**self._kwargs)
        except BaseException as exc:
            self.error = exc


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def run_training_loop(
    *,
    mode: str,
    batch_iter: Iterable[dict[str, Any]],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    num_steps: int,
    warmup_steps: int,
    simulated_compute_time_ms: float = 0.0,
    extra_summary: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    resource_monitor = ResourceMonitor(sample_interval_seconds=0.25, logger=LOGGER)
    resource_monitor.start()

    rows: list[dict[str, Any]] = []
    model.train()
    step = 0
    batch_iter_obj = iter(batch_iter)
    start_time = time.perf_counter()

    try:
        while step < num_steps:
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            try:
                batch = next(batch_iter_obj)
            except StopIteration:
                break
            data_time_sec = time.perf_counter() - data_start

            baseline_io_time_sec = 0.0
            baseline_decode_time_sec = 0.0
            baseline_transform_time_sec = 0.0

            batchflow_worker_io_time_sec = 0.0
            batchflow_worker_decode_time_sec = 0.0
            batchflow_worker_transform_time_sec = 0.0
            batchflow_worker_stack_time_sec = 0.0
            batchflow_worker_serialize_time_sec = 0.0
            batchflow_fetch_time_sec = 0.0

            batchflow_planner_rpc_time_sec = 0.0
            batchflow_planner_sleep_time_sec = 0.0
            batchflow_planner_wait_total_time_sec = 0.0
            batchflow_planner_pending_polls = 0.0

            if "io_time_sec" in batch:
                baseline_io_time_sec = float(batch["io_time_sec"].sum().item())
            if "decode_time_sec" in batch:
                baseline_decode_time_sec = float(batch["decode_time_sec"].sum().item())
            if "transform_time_sec" in batch:
                baseline_transform_time_sec = float(batch["transform_time_sec"].sum().item())

            if "worker_io_time_sec" in batch:
                batchflow_worker_io_time_sec = float(batch["worker_io_time_sec"].sum().item())
            if "worker_decode_time_sec" in batch:
                batchflow_worker_decode_time_sec = float(batch["worker_decode_time_sec"].sum().item())
            if "worker_transform_time_sec" in batch:
                batchflow_worker_transform_time_sec = float(batch["worker_transform_time_sec"].sum().item())
            if "worker_stack_time_sec" in batch:
                batchflow_worker_stack_time_sec = float(batch["worker_stack_time_sec"])
            if "worker_serialize_time_sec" in batch:
                batchflow_worker_serialize_time_sec = float(batch["worker_serialize_time_sec"])
            if "fetch_time_sec" in batch:
                batchflow_fetch_time_sec = float(batch["fetch_time_sec"])

            if "planner_rpc_time_sec" in batch:
                batchflow_planner_rpc_time_sec = float(batch["planner_rpc_time_sec"])
            if "planner_sleep_time_sec" in batch:
                batchflow_planner_sleep_time_sec = float(batch["planner_sleep_time_sec"])
            if "planner_wait_total_time_sec" in batch:
                batchflow_planner_wait_total_time_sec = float(batch["planner_wait_total_time_sec"])
            if "planner_pending_polls" in batch:
                batchflow_planner_pending_polls = float(batch["planner_pending_polls"])

            images = prepare_model_images(batch["image"])
            labels = batch["label"].long()

            compute_start = time.perf_counter()

            if simulated_compute_time_ms > 0:
                time.sleep(simulated_compute_time_ms / 1000.0)
                loss_value = 0.0
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss_value = float(loss.item())

            compute_time_sec = time.perf_counter() - compute_start
            step_time_sec = time.perf_counter() - step_start

            batch_size = int(images.shape[0])
            samples_per_sec = batch_size / max(step_time_sec, 1e-12)
            is_warmup = step < warmup_steps

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            row = {
                "mode": mode,
                "step": step,
                "warmup": int(is_warmup),
                "batch_size": batch_size,
                "loss": loss_value,
                "data_time_sec": data_time_sec,
                "compute_time_sec": compute_time_sec,
                "step_time_sec": step_time_sec,
                "samples_per_sec": samples_per_sec,
                "rolling_samples_per_sec": throughput_meter.avg,
                "avg_data_time_sec": data_time_meter.avg,
                "avg_compute_time_sec": compute_time_meter.avg,
                "avg_step_time_sec": step_time_meter.avg,
                "batch_index": int(batch.get("batch_index", -1)),
                "batch_id": str(batch.get("batch_id", "")),
                "job_id": str(batch.get("job_id", "")),
                "baseline_io_time_sec": baseline_io_time_sec,
                "baseline_decode_time_sec": baseline_decode_time_sec,
                "baseline_transform_time_sec": baseline_transform_time_sec,
                "batchflow_worker_io_time_sec": batchflow_worker_io_time_sec,
                "batchflow_worker_decode_time_sec": batchflow_worker_decode_time_sec,
                "batchflow_worker_transform_time_sec": batchflow_worker_transform_time_sec,
                "batchflow_worker_stack_time_sec": batchflow_worker_stack_time_sec,
                "batchflow_worker_serialize_time_sec": batchflow_worker_serialize_time_sec,
                "batchflow_fetch_time_sec": batchflow_fetch_time_sec,
                "batchflow_planner_rpc_time_sec": batchflow_planner_rpc_time_sec,
                "batchflow_planner_sleep_time_sec": batchflow_planner_sleep_time_sec,
                "batchflow_planner_wait_total_time_sec": batchflow_planner_wait_total_time_sec,
                "batchflow_planner_pending_polls": batchflow_planner_pending_polls,
                "elapsed_time_sec": time.perf_counter() - start_time,
                "simulated_compute_time_ms": simulated_compute_time_ms,
            }
            if extra_summary:
                row.update(extra_summary)

            rows.append(row)

            LOGGER.info(
                "[%s] step=%s batch_size=%s loss=%.4f data=%.4fs compute=%.4fs step=%.4fs sps=%.2f",
                mode,
                step,
                batch_size,
                loss_value,
                data_time_sec,
                compute_time_sec,
                step_time_sec,
                samples_per_sec,
            )

            step += 1

    finally:
        close_fn = getattr(batch_iter_obj, "close", None)
        if callable(close_fn):
            close_fn()

    resource_summary = resource_monitor.stop()

    valid_rows = rows[warmup_steps:] if len(rows) > warmup_steps else rows
    total_time_sec, batches_per_sec, samples_per_sec = throughput_from_rows(valid_rows)

    avg_data_time_sec = avg(valid_rows, "data_time_sec")
    avg_compute_time_sec = avg(valid_rows, "compute_time_sec")

    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "total_time_sec": total_time_sec,
        "batches_per_sec": batches_per_sec,
        "samples_per_sec": samples_per_sec,
        "avg_data_time_sec": avg_data_time_sec,
        "avg_compute_time_sec": avg_compute_time_sec,
        "avg_step_time_sec": avg(valid_rows, "step_time_sec"),
        "avg_baseline_io_time_sec": avg(valid_rows, "baseline_io_time_sec"),
        "avg_baseline_decode_time_sec": avg(valid_rows, "baseline_decode_time_sec"),
        "avg_baseline_transform_time_sec": avg(valid_rows, "baseline_transform_time_sec"),
        "avg_batchflow_worker_io_time_sec": avg(valid_rows, "batchflow_worker_io_time_sec"),
        "avg_batchflow_worker_decode_time_sec": avg(valid_rows, "batchflow_worker_decode_time_sec"),
        "avg_batchflow_worker_transform_time_sec": avg(valid_rows, "batchflow_worker_transform_time_sec"),
        "avg_batchflow_worker_stack_time_sec": avg(valid_rows, "batchflow_worker_stack_time_sec"),
        "avg_batchflow_worker_serialize_time_sec": avg(valid_rows, "batchflow_worker_serialize_time_sec"),
        "avg_batchflow_fetch_time_sec": avg(valid_rows, "batchflow_fetch_time_sec"),
        "avg_batchflow_planner_rpc_time_sec": avg(valid_rows, "batchflow_planner_rpc_time_sec"),
        "avg_batchflow_planner_sleep_time_sec": avg(valid_rows, "batchflow_planner_sleep_time_sec"),
        "avg_batchflow_planner_wait_total_time_sec": avg(valid_rows, "batchflow_planner_wait_total_time_sec"),
        "avg_batchflow_planner_pending_polls": avg(valid_rows, "batchflow_planner_pending_polls"),
        **build_data_bottleneck_metrics(
            avg_data_time_sec=avg_data_time_sec,
            avg_compute_time_sec=avg_compute_time_sec,
        ),
        **resource_summary,
    }
    if extra_summary:
        summary.update(extra_summary)

    return rows, summary


def build_pytorch_dataset(config: Any) -> S3ImageFolderDataset:
    return S3ImageFolderDataset(
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        prefix_uri=config.dataset_uri,
        split=config.split,
        region_name=config.region_name,
        transform_name=config.transform_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
        simulated_processing_delay_ms=config.simulated_processing_delay_ms,
    )


def build_batchflow_dataset(
    *,
    config: Any,
    job_name: str,
    system_name: str,
) -> BatchFlowIterableDataset:
    pipeline_id = f"imagefolder-{config.transform_name}-{system_name}"

    ds_cfg = BatchFlowTorchConfig(
        planner_addr=config.planner_addr,
        job_id="",
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        pipeline_id=pipeline_id,
        pipeline_version="v1",
        epoch=0,
        rank=0,
        world_size=1,
        batch_size=config.batch_size,
        drop_last=False,
        shuffle=True,
        seed=config.seed,
        lookahead_batches=config.batchflow_lookahead_batches,
        request_poll_interval_seconds=0.05,
        fetch_timeout_seconds=30.0,
        planner_timeout_seconds=5.0,
        prefetch_batches=config.batchflow_prefetch_batches,
        queue_get_timeout_seconds=0.5,
    )
    return BatchFlowIterableDataset(ds_cfg)


def run_jobs_concurrently(
    *,
    job_specs: list[Any],
    target_fn: Callable[..., JobRunResult],
    target_kwargs_builder: Callable[[Any], dict[str, Any]],
) -> dict[str, JobRunResult]:
    threads: list[JobThread] = []

    for job_spec in job_specs:
        th = JobThread(
            target=target_fn,
            kwargs=target_kwargs_builder(job_spec),
            name=f"job-thread-{job_spec.job_name}",
        )
        threads.append(th)

    for th in threads:
        th.start()

    for th in threads:
        th.join()

    results: dict[str, JobRunResult] = {}
    for th in threads:
        if th.error is not None:
            raise th.error
        assert th.result is not None
        results[th.result.summary_row["job_name"]] = th.result

    return results


def build_batchflow_runtime(config: Any) -> tuple[BatchFlowRuntime, int]:
    cache_root = config.tmp_dir / f"multi_job_cache_{time.strftime('%Y%m%d_%H%M%S')}"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        prefix_uri=config.dataset_uri,
        split=config.split,
        region_name=config.region_name,
        extra_sample_metadata={
            "transform_name": config.transform_name,
            "simulated_processing_delay_ms": str(config.simulated_processing_delay_ms),
        },
    )
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(
        lookahead_default=config.batchflow_lookahead_batches
    )
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=config.scheduler_ready_ahead_target,
        )
    )
    planner_service = PlannerService(
        store=store,
        batch_planner=batch_planner,
        scheduler=scheduler,
    )
    planner_service.register_dataset(manifest)

    planner_server = serve_grpc(
        planner_service,
        host="127.0.0.1",
        port=config.planner_port,
        max_workers=8,
    )

    workers = []
    for i in range(config.total_batchflow_workers):
        worker = make_default_worker(
            planner_addr=config.planner_addr,
            cache_root=str(cache_root),
            worker_id=f"multi-worker-{i}",
            fetch_host="127.0.0.1",
            fetch_port=config.batchflow_worker_fetch_ports_start + i,
            transform_name=config.transform_name,
            simulated_processing_delay_ms=config.simulated_processing_delay_ms,
            enable_simulated_delay=False,
            records_per_second=0.0,
            s3_threads=config.batchflow_s3_threads,
            decode_transform_threads=config.batchflow_decode_transform_threads,
            poll_interval_seconds=config.batchflow_worker_poll_interval_seconds,
            transient_storage_backend=config.transient_storage_backend,
        )
        workers.append(worker)

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    runtime = BatchFlowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        store=store,
        cache_root=cache_root,
    )
    return runtime, num_classes