from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from batchflow.experiments.common.job_types import JobSpec
from batchflow.experiments.common.metrics import build_aggregate_summary
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.worker.grpc_runtime import make_default_worker

LOGGER = logging.getLogger("batchflow.experiments.multi_job_runner")


@dataclass(frozen=True)
class MultiJobRunResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass
class MultiJobBatchFlowRuntime:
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
        target: Callable[..., MultiJobRunResult],
        kwargs: dict[str, Any],
        name: str,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self._target = target
        self._kwargs = kwargs
        self.result: Optional[MultiJobRunResult] = None
        self.error: Optional[BaseException] = None

    def run(self) -> None:
        try:
            self.result = self._target(**self._kwargs)
        except BaseException as exc:
            self.error = exc


def run_jobs_concurrently(
    *,
    job_specs: list[JobSpec],
    target_fn: Callable[..., MultiJobRunResult],
    target_kwargs_builder: Callable[[JobSpec], dict[str, Any]],
) -> dict[str, MultiJobRunResult]:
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

    results: dict[str, MultiJobRunResult] = {}
    for th in threads:
        if th.error is not None:
            raise th.error
        assert th.result is not None
        results[th.result.summary_row["job_name"]] = th.result

    return results


def build_multi_job_batchflow_runtime(
    config: Any,
) -> tuple[MultiJobBatchFlowRuntime, int]:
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

    runtime = MultiJobBatchFlowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        store=store,
        cache_root=cache_root,
    )
    return runtime, num_classes


def build_system_aggregate_row(
    *,
    system_name: str,
    job_specs: list[JobSpec],
    results: dict[str, MultiJobRunResult],
    config: Any,
) -> dict[str, Any]:
    return build_aggregate_summary(
        system_name=system_name,
        job_specs=job_specs,
        results=results,
        config=config,
    )