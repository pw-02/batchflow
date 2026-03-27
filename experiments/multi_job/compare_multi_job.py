from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Queue, Empty
from typing import Any, Callable, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.common.io import ExperimentCsvWriters
from experiments.common.job_types import JobSpec
from experiments.common.metrics import build_aggregate_summary
from experiments.common.model_zoo import build_model
from experiments.common.runner_core import run_training_loop, set_seed
from experiments.multi_job.multi_job_configs import (
    MultiJobExperimentBundle,
    MultiJobExperimentConfig,
    MultiJobRunSpec,
    experiment_registry,
)

from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.worker.grpc_runtime import make_default_worker

LOGGER = logging.getLogger("batchflow.experiments.compare_multi_job")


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
        run_spec: MultiJobRunSpec,
        target: Callable[..., MultiJobRunResult],
        kwargs: dict[str, Any],
        completion_queue: Queue,
        name: str,
    ) -> None:
        super().__init__(name=name, daemon=True)
        self.run_spec = run_spec
        self._target = target
        self._kwargs = kwargs
        self._completion_queue = completion_queue
        self.result: Optional[MultiJobRunResult] = None
        self.error: Optional[BaseException] = None

    def run(self) -> None:
        try:
            self.result = self._target(**self._kwargs)
        except BaseException as exc:
            self.error = exc
        finally:
            self._completion_queue.put(self)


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
            scheduling_mode="fifo_static",  # "fifo_static" | "planner_adaptive" | "trainer_feedback"
            trainer_feedback_weight=100.0,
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


def _effective_batchflow_worker_count(
    config: MultiJobExperimentConfig,
    run_spec: MultiJobRunSpec,
) -> int:
    return (
        run_spec.batchflow_worker_count
        if run_spec.batchflow_worker_count > 0
        else config.total_batchflow_workers
    )


def _run_pytorch_job(
    *,
    config: MultiJobExperimentConfig,
    run_spec: MultiJobRunSpec,
    num_classes: int,
) -> MultiJobRunResult:
    from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset

    job_spec = run_spec.job_spec
    set_seed(config.seed)

    dataset = S3ImageFolderDataset(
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

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=run_spec.pytorch_num_workers,
        persistent_workers=(
            run_spec.pytorch_persistent_workers
            if run_spec.pytorch_num_workers > 0
            else False
        ),
    )

    model_name = job_spec.model_name if job_spec.compute_mode == "real_model" else "tiny"
    model = build_model(
        model_name,
        num_classes=num_classes,
        pretrained=job_spec.pretrained,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    simulated_compute_time_s = (
        job_spec.simulated_compute_time_s
        if job_spec.compute_mode == "simulated"
        else 0.0
    )

    extra = {
        "system": job_spec.system,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "pytorch_num_workers": run_spec.pytorch_num_workers,
        "pytorch_persistent_workers": int(run_spec.pytorch_persistent_workers),
        "batchflow_worker_count": 0,
        "transform_name": config.transform_name,
        "scheduler_mode": "n/a",
    }

    step_rows, summary = run_training_loop(
        mode=job_spec.job_name,
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=config.num_steps,
        warmup_steps=config.warmup_steps,
        simulated_compute_time_s=simulated_compute_time_s,
        extra_summary=extra,
    )
    return MultiJobRunResult(step_rows=step_rows, summary_row=summary)


def _run_batchflow_job(
    *,
    config: MultiJobExperimentConfig,
    run_spec: MultiJobRunSpec,
    num_classes: int,
) -> MultiJobRunResult:
    from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig

    job_spec = run_spec.job_spec
    effective_worker_count = _effective_batchflow_worker_count(config, run_spec)

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=config.planner_addr,
            job_id="",
            dataset_id=config.dataset_name,
            dataset_version=config.dataset_version,
            pipeline_id=f"imagefolder-{config.transform_name}-{job_spec.system}",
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
    )

    model_name = job_spec.model_name if job_spec.compute_mode == "real_model" else "tiny"
    model = build_model(
        model_name,
        num_classes=num_classes,
        pretrained=job_spec.pretrained,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    simulated_compute_time_s = (
        job_spec.simulated_compute_time_s
        if job_spec.compute_mode == "simulated"
        else 0.0
    )

    extra = {
        "system": job_spec.system,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "pytorch_num_workers": 0,
        "pytorch_persistent_workers": 0,
        "batchflow_worker_count": effective_worker_count,
        "transform_name": config.transform_name,
        "scheduler_mode": config.scheduler_mode,
    }

    step_rows, summary = run_training_loop(
        mode=job_spec.job_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=config.num_steps,
        warmup_steps=config.warmup_steps,
        simulated_compute_time_s=simulated_compute_time_s,
        extra_summary=extra,
    )
    return MultiJobRunResult(step_rows=step_rows, summary_row=summary)


def _write_job_result(
    *,
    writers: ExperimentCsvWriters,
    bundle: MultiJobExperimentBundle,
    config: MultiJobExperimentConfig,
    system_name: str,
    result: MultiJobRunResult,
    run_id: str,
    run_timestamp: str,
) -> None:
    for row in result.step_rows:
        row["run_id"] = run_id
        row["run_timestamp"] = run_timestamp
        row["experiment_name"] = bundle.name
        row["experiment_config_name"] = bundle.name
        row["selected_systems"] = ",".join(config.selected_systems)
        row["system_group"] = system_name

    summary = dict(result.summary_row)
    summary["run_id"] = run_id
    summary["run_timestamp"] = run_timestamp
    summary["experiment_name"] = bundle.name
    summary["experiment_config_name"] = bundle.name
    summary["selected_systems"] = ",".join(config.selected_systems)
    summary["system_group"] = system_name

    writers.log_step_rows(result.step_rows)
    writers.log_summary_row(summary)
    writers.flush()


def _run_group_streaming(
    *,
    system_name: str,
    run_specs: tuple[MultiJobRunSpec, ...],
    target_fn: Callable[..., MultiJobRunResult],
    target_kwargs_builder: Callable[[MultiJobRunSpec], dict[str, Any]],
    writers: ExperimentCsvWriters,
    bundle: MultiJobExperimentBundle,
    config: MultiJobExperimentConfig,
    run_id: str,
    run_timestamp: str,
) -> dict[str, MultiJobRunResult]:
    completion_queue: Queue = Queue()
    threads: list[JobThread] = []

    for run_spec in run_specs:
        th = JobThread(
            run_spec=run_spec,
            target=target_fn,
            kwargs=target_kwargs_builder(run_spec),
            completion_queue=completion_queue,
            name=f"job-thread-{run_spec.job_spec.job_name}",
        )
        threads.append(th)

    for th in threads:
        th.start()

    results: dict[str, MultiJobRunResult] = {}
    completed = 0

    while completed < len(threads):
        try:
            th = completion_queue.get(timeout=0.5)
        except Empty:
            continue

        completed += 1

        if th.error is not None:
            raise th.error

        assert th.result is not None
        job_name = th.run_spec.job_spec.job_name
        results[job_name] = th.result

        _write_job_result(
            writers=writers,
            bundle=bundle,
            config=config,
            system_name=system_name,
            result=th.result,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )

        LOGGER.info(
            "finished job within bundle: experiment=%s system=%s job=%s (%s/%s)",
            bundle.name,
            system_name,
            job_name,
            completed,
            len(threads),
        )

    for th in threads:
        th.join()

    return results


def _run_bundle(
    *,
    bundle: MultiJobExperimentBundle,
    writers: ExperimentCsvWriters,
    run_id: str,
    run_timestamp: str,
) -> None:
    config = bundle.config

    LOGGER.info("starting multi-job experiment=%s", bundle.name)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        prefix_uri=config.dataset_uri,
        split=config.split,
        region_name=config.region_name,
    )
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    if "pytorch" in config.selected_systems and bundle.pytorch_jobs:
        pytorch_results = _run_group_streaming(
            system_name="pytorch",
            run_specs=bundle.pytorch_jobs,
            target_fn=_run_pytorch_job,
            target_kwargs_builder=lambda run_spec: {
                "config": config,
                "run_spec": run_spec,
                "num_classes": num_classes,
            },
            writers=writers,
            bundle=bundle,
            config=config,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )

        aggregate = build_aggregate_summary(
            system_name="pytorch",
            job_specs=[rs.job_spec for rs in bundle.pytorch_jobs],
            results=pytorch_results,
            config=config,
        )
        aggregate["run_id"] = run_id
        aggregate["run_timestamp"] = run_timestamp
        aggregate["experiment_name"] = bundle.name
        aggregate["experiment_config_name"] = bundle.name
        aggregate["selected_systems"] = ",".join(config.selected_systems)

        writers.log_aggregate_summary_row(aggregate)
        writers.flush()
        LOGGER.info("flushed aggregate for experiment=%s system=pytorch", bundle.name)

    if "batchflow_static" in config.selected_systems and bundle.batchflow_static_jobs:
        config_static = replace(config, scheduler_mode="static")

        max_override = max(
            [rs.batchflow_worker_count for rs in bundle.batchflow_static_jobs] + [0]
        )
        if max_override > 0:
            config_static = replace(config_static, total_batchflow_workers=max_override)

        runtime_static, num_classes_static = build_multi_job_batchflow_runtime(config_static)
        try:
            static_results = _run_group_streaming(
                system_name="batchflow_static",
                run_specs=bundle.batchflow_static_jobs,
                target_fn=_run_batchflow_job,
                target_kwargs_builder=lambda run_spec: {
                    "config": config_static,
                    "run_spec": run_spec,
                    "num_classes": num_classes_static,
                },
                writers=writers,
                bundle=bundle,
                config=config_static,
                run_id=run_id,
                run_timestamp=run_timestamp,
            )
        finally:
            runtime_static.shutdown()

        aggregate = build_aggregate_summary(
            system_name="batchflow_static",
            job_specs=[rs.job_spec for rs in bundle.batchflow_static_jobs],
            results=static_results,
            config=config_static,
        )
        aggregate["run_id"] = run_id
        aggregate["run_timestamp"] = run_timestamp
        aggregate["experiment_name"] = bundle.name
        aggregate["experiment_config_name"] = bundle.name
        aggregate["selected_systems"] = ",".join(config_static.selected_systems)

        writers.log_aggregate_summary_row(aggregate)
        writers.flush()
        LOGGER.info("flushed aggregate for experiment=%s system=batchflow_static", bundle.name)

    if "batchflow_dynamic" in config.selected_systems and bundle.batchflow_dynamic_jobs:
        config_dynamic = replace(config, scheduler_mode="dynamic")

        max_override = max(
            [rs.batchflow_worker_count for rs in bundle.batchflow_dynamic_jobs] + [0]
        )
        if max_override > 0:
            config_dynamic = replace(config_dynamic, total_batchflow_workers=max_override)

        runtime_dynamic, num_classes_dynamic = build_multi_job_batchflow_runtime(config_dynamic)
        try:
            dynamic_results = _run_group_streaming(
                system_name="batchflow_dynamic",
                run_specs=bundle.batchflow_dynamic_jobs,
                target_fn=_run_batchflow_job,
                target_kwargs_builder=lambda run_spec: {
                    "config": config_dynamic,
                    "run_spec": run_spec,
                    "num_classes": num_classes_dynamic,
                },
                writers=writers,
                bundle=bundle,
                config=config_dynamic,
                run_id=run_id,
                run_timestamp=run_timestamp,
            )
        finally:
            runtime_dynamic.shutdown()

        aggregate = build_aggregate_summary(
            system_name="batchflow_dynamic",
            job_specs=[rs.job_spec for rs in bundle.batchflow_dynamic_jobs],
            results=dynamic_results,
            config=config_dynamic,
        )
        aggregate["run_id"] = run_id
        aggregate["run_timestamp"] = run_timestamp
        aggregate["experiment_name"] = bundle.name
        aggregate["experiment_config_name"] = bundle.name
        aggregate["selected_systems"] = ",".join(config_dynamic.selected_systems)

        writers.log_aggregate_summary_row(aggregate)
        writers.flush()
        LOGGER.info("flushed aggregate for experiment=%s system=batchflow_dynamic", bundle.name)

    writers.flush()
    LOGGER.info("finished experiment=%s", bundle.name)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    selected_experiments = [
        "two_job_fast_slow_simulated",
        # "two_job_real_models",
    ]

    out_dir = Path("results") / "compare_multi_job"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    for experiment_name in selected_experiments:
        bundle = registry[experiment_name]
        _run_bundle(
            bundle=bundle,
            writers=writers,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )

    writers.close()
    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()