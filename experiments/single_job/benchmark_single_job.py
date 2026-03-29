from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker

from experiments.common.io import ExperimentCsvWriters
from experiments.common.job_types import JobSpec
from experiments.common.model_zoo import build_model
from experiments.common.runner_core import run_training_loop, set_seed, resolve_device_and_amp
from experiments.single_job.single_job_configs import (
    experiment_registry,
    SingleJobExperimentBundle,
    SingleJobRunSpec,
)

LOGGER = logging.getLogger("batchflow.experiments.compare_single_job")


def _effective_transform_name(config: Any, run_spec: SingleJobRunSpec) -> str:
    return run_spec.transform_name or config.transform_name


@dataclass(frozen=True)
class SingleJobRunResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass(frozen=True)
class WorkerProcessConfig:
    planner_addr: str
    cache_root: str
    worker_id: str
    fetch_host: str
    fetch_port: int
    transform_name: str
    simulated_processing_delay_ms: float
    enable_simulated_delay: bool
    records_per_second: float
    s3_threads: int
    decode_transform_threads: int
    poll_interval_seconds: float
    transient_storage_backend: str


@dataclass
class WorkerProcessHandle:
    process: mp.Process
    stop_event: Any
    worker_id: str
    fetch_port: int


@dataclass
class SingleJobBatchFlowRuntime:
    planner_service: PlannerService
    planner_server: Any
    workers: list[Any]
    worker_processes: list[WorkerProcessHandle]
    store: PlannerStore
    cache_root: Path
    worker_launch_mode: str

    def shutdown(self) -> None:
        if self.worker_launch_mode == "process":
            for handle in self.worker_processes:
                try:
                    handle.stop_event.set()
                except Exception:
                    LOGGER.exception("failed to signal worker stop worker_id=%s", handle.worker_id)

            for handle in self.worker_processes:
                try:
                    handle.process.join(timeout=10.0)
                    if handle.process.is_alive():
                        LOGGER.warning(
                            "terminating worker process worker_id=%s pid=%s",
                            handle.worker_id,
                            handle.process.pid,
                        )
                        handle.process.terminate()
                        handle.process.join(timeout=5.0)
                except Exception:
                    LOGGER.exception("failed to stop worker process worker_id=%s", handle.worker_id)
        else:
            for worker in self.workers:
                try:
                    worker.stop()
                except Exception:
                    LOGGER.exception("failed to stop in-process worker")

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


def worker_process_main(
    cfg: WorkerProcessConfig,
    stop_event: Any,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    worker = make_default_worker(
        planner_addr=cfg.planner_addr,
        cache_root=cfg.cache_root,
        worker_id=cfg.worker_id,
        fetch_host=cfg.fetch_host,
        fetch_port=cfg.fetch_port,
        transform_name=cfg.transform_name,
        simulated_processing_delay_ms=cfg.simulated_processing_delay_ms,
        enable_simulated_delay=cfg.enable_simulated_delay,
        records_per_second=cfg.records_per_second,
        s3_threads=cfg.s3_threads,
        decode_transform_threads=cfg.decode_transform_threads,
        poll_interval_seconds=cfg.poll_interval_seconds,
        transient_storage_backend=cfg.transient_storage_backend,
    )

    LOGGER.info(
        "starting worker process worker_id=%s fetch_port=%s",
        cfg.worker_id,
        cfg.fetch_port,
    )

    try:
        worker.start()
        while not stop_event.is_set():
            time.sleep(0.25)
    finally:
        try:
            worker.stop()
        except Exception:
            LOGGER.exception("failed to stop worker process worker_id=%s", cfg.worker_id)


def build_single_job_batchflow_runtime(
    config: Any,
    *,
    worker_count: int,
    transform_name: str,
) -> tuple[SingleJobBatchFlowRuntime, int]:
    cache_root = config.tmp_dir / f"single_job_cache_{time.strftime('%Y%m%d_%H%M%S')}"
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
            "transform_name": transform_name,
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
            ready_ahead_target=getattr(config, "scheduler_ready_ahead_target", 8),
            scheduling_mode=getattr(config, "scheduler_mode", "fifo_static"),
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

    worker_launch_mode = getattr(config, "worker_launch_mode", "thread")

    workers: list[Any] = []
    worker_processes: list[WorkerProcessHandle] = []

    if worker_launch_mode == "process":
        ctx = mp.get_context("spawn")

        for i in range(worker_count):
            worker_id = f"single-worker-{i}"
            fetch_port = config.batchflow_worker_fetch_ports_start + i
            stop_event = ctx.Event()

            proc_cfg = WorkerProcessConfig(
                planner_addr=config.planner_addr,
                cache_root=str(cache_root),
                worker_id=worker_id,
                fetch_host="127.0.0.1",
                fetch_port=fetch_port,
                transform_name=transform_name,
                simulated_processing_delay_ms=config.simulated_processing_delay_ms,
                enable_simulated_delay=False,
                records_per_second=0.0,
                s3_threads=config.batchflow_s3_threads,
                decode_transform_threads=config.batchflow_decode_transform_threads,
                poll_interval_seconds=config.batchflow_worker_poll_interval_seconds,
                transient_storage_backend=config.transient_storage_backend,
            )

            proc = ctx.Process(
                target=worker_process_main,
                args=(proc_cfg, stop_event),
                daemon=False,
                name=worker_id,
            )
            proc.start()

            worker_processes.append(
                WorkerProcessHandle(
                    process=proc,
                    stop_event=stop_event,
                    worker_id=worker_id,
                    fetch_port=fetch_port,
                )
            )
    else:
        for i in range(worker_count):
            worker = make_default_worker(
                planner_addr=config.planner_addr,
                cache_root=str(cache_root),
                worker_id=f"single-worker-{i}",
                fetch_host="127.0.0.1",
                fetch_port=config.batchflow_worker_fetch_ports_start + i,
                transform_name=transform_name,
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

    print(f"launched {worker_count} workers with launch mode={worker_launch_mode}, waiting for them to be ready...")
    time.sleep(30 if worker_launch_mode == "process" else 2)

    runtime = SingleJobBatchFlowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        worker_processes=worker_processes,
        store=store,
        cache_root=cache_root,
        worker_launch_mode=worker_launch_mode,
    )
    return runtime, num_classes


def run_pytorch_single_job(
    *,
    config: Any,
    run_spec: Any,
    pytorch_num_workers: int = 0,
    pytorch_persistent_workers: bool = False,
) -> SingleJobRunResult:
    set_seed(config.seed)

    device, use_amp = resolve_device_and_amp(config)
    job_spec = run_spec.job_spec
    transform_name = run_spec.transform_name or config.transform_name

    dataset = S3ImageFolderDataset(
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        prefix_uri=config.dataset_uri,
        split=config.split,
        region_name=config.region_name,
        transform_name=transform_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
        simulated_processing_delay_ms=config.simulated_processing_delay_ms,
    )
    num_classes = len(dataset.class_to_idx)

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=pytorch_num_workers,
        persistent_workers=(
            pytorch_persistent_workers if pytorch_num_workers > 0 else False
        ),
        pin_memory=(device.type == "cuda"),
    )

    model_name = job_spec.model_name if job_spec.compute_mode == "real_model" else "tiny"
    model = build_model(
        model_name,
        num_classes=num_classes,
        pretrained=job_spec.pretrained,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    simulated_compute_time_s = (
        job_spec.simulated_compute_time_s
        if job_spec.compute_mode == "simulated"
        else 0.0
    )

    extra = {
        "system": "pytorch",
        "run_name": job_spec.job_name,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "pytorch_num_workers": pytorch_num_workers,
        "pytorch_persistent_workers": int(pytorch_persistent_workers),
        "batchflow_worker_count": 0,
        "transform_name": transform_name,
        "device": str(device),
        "use_amp": int(use_amp),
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
        device=device,
        use_amp=use_amp,
        show_progress=True,
        progress_desc=job_spec.job_name,
    )
    return SingleJobRunResult(step_rows=step_rows, summary_row=summary)


def run_batchflow_single_job(
    *,
    config: Any,
    run_spec: Any,
    worker_count: int,
    num_classes: int,
) -> SingleJobRunResult:
    device, use_amp = resolve_device_and_amp(config)
    job_spec = run_spec.job_spec
    transform_name = run_spec.transform_name or config.transform_name

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=config.planner_addr,
            job_id="",
            dataset_id=config.dataset_name,
            dataset_version=config.dataset_version,
            pipeline_id=f"imagefolder-{transform_name}",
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
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    simulated_compute_time_s = (
        job_spec.simulated_compute_time_s
        if job_spec.compute_mode == "simulated"
        else 0.0
    )

    extra = {
        "system": job_spec.system,
        "run_name": job_spec.job_name,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "pytorch_num_workers": 0,
        "pytorch_persistent_workers": 0,
        "batchflow_worker_count": worker_count,
        "transform_name": transform_name,
        "device": str(device),
        "use_amp": int(use_amp),
        "worker_launch_mode": getattr(config, "worker_launch_mode", "process"),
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
        device=device,
        use_amp=use_amp,
        show_progress=True,
        progress_desc=job_spec.job_name,
    )

    return SingleJobRunResult(step_rows=step_rows, summary_row=summary)


def _run_bundle(
    *,
    bundle: SingleJobExperimentBundle,
    writers: ExperimentCsvWriters,
    run_id: str,
    run_timestamp: str,
) -> None:
    config = bundle.config

    LOGGER.info("starting single-job experiment=%s", bundle.name)

    for run_spec in bundle.run_specs:
        result = None
        transform_name = _effective_transform_name(config, run_spec)

        LOGGER.info(
            "starting run: experiment=%s run=%s system=%s model=%s transform=%s",
            bundle.name,
            run_spec.run_name,
            run_spec.job_spec.system,
            run_spec.job_spec.model_name,
            transform_name,
        )

        if run_spec.job_spec.system == "pytorch":
            if "pytorch" not in config.selected_systems:
                continue

            result = run_pytorch_single_job(
                config=config,
                run_spec=run_spec,
                pytorch_num_workers=run_spec.pytorch_num_workers,
                pytorch_persistent_workers=run_spec.pytorch_persistent_workers,
            )

        elif run_spec.job_spec.system == "batchflow":
            if "batchflow" not in config.selected_systems:
                continue

            runtime, num_classes = build_single_job_batchflow_runtime(
                config,
                worker_count=run_spec.batchflow_worker_count,
                transform_name=transform_name,
            )
            try:
                result = run_batchflow_single_job(
                    config=config,
                    run_spec=run_spec,
                    worker_count=run_spec.batchflow_worker_count,
                    num_classes=num_classes,
                )
            finally:
                runtime.shutdown()

        else:
            raise ValueError(f"unsupported single-job system={run_spec.job_spec.system}")

        assert result is not None

        for row in result.step_rows:
            row["run_id"] = run_id
            row["run_timestamp"] = run_timestamp
            row["experiment_name"] = bundle.name
            row["experiment_config_name"] = bundle.name
            row["selected_systems"] = ",".join(config.selected_systems)

        summary = dict(result.summary_row)
        summary["run_id"] = run_id
        summary["run_timestamp"] = run_timestamp
        summary["experiment_name"] = bundle.name
        summary["experiment_config_name"] = bundle.name
        summary["selected_systems"] = ",".join(config.selected_systems)

        writers.log_step_rows(result.step_rows)
        writers.log_summary_row(summary)
        writers.flush()

        LOGGER.info("finished run: experiment=%s run=%s", bundle.name, run_spec.run_name)
        LOGGER.info(
            "summary for experiment=%s run=%s: %s",
            bundle.name,
            run_spec.run_name,
            ", ".join(
                f"{k}={v}"
                for k, v in summary.items()
                if k not in {
                    "run_id",
                    "run_timestamp",
                    "experiment_name",
                    "experiment_config_name",
                    "selected_systems",
                }
            ),
        )

    writers.flush()
    LOGGER.info("finished single-job experiment=%s", bundle.name)


def main() -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    selected_experiments = [
        "pytorch_single_job_single",
        # "batchflow_single_job_single_48_workers",
    ]

    out_dir = Path("results") / "compare_single_job"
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

        # Optional: force worker launch mode here for scratch testing.
        # bundle = replace(bundle, config=replace(bundle.config, worker_launch_mode="process"))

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