from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import nn

from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.worker_process_entry import (
    WorkerProcessConfig,
    worker_process_main,
)

from experiments.common.io import ExperimentCsvWriters
from experiments.common.job_types import JobSpec
from experiments.common.model_zoo import build_model
from experiments.common.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)
from experiments.single_job.single_job_configs import _base_config

LOGGER = logging.getLogger("batchflow.experiments.run_batchflow_only_mp")


@dataclass(frozen=True)
class BatchflowOnlyRunSpec:
    run_name: str
    job_spec: JobSpec
    transform_name: str | None = None
    batchflow_worker_count: int = 1
    scheduler_mode: str = "planner_adaptive"   # "fifo_static" | "planner_adaptive" | "trainer_feedback"
    trainer_feedback_weight: float = 100.0


@dataclass(frozen=True)
class BatchflowOnlyRunResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass
class WorkerProcessHandle:
    process: mp.Process
    stop_event: Any
    worker_id: str
    fetch_port: int


@dataclass
class BatchflowOnlyRuntime:
    planner_service: PlannerService
    planner_server: Any
    worker_handles: list[WorkerProcessHandle]
    store: PlannerStore
    cache_root: Path

    def shutdown(self) -> None:
        LOGGER.info("shutting down runtime with %s worker processes", len(self.worker_handles))

        for handle in self.worker_handles:
            try:
                handle.stop_event.set()
            except Exception:
                LOGGER.exception("failed to signal stop for worker_id=%s", handle.worker_id)

        for handle in self.worker_handles:
            try:
                handle.process.join(timeout=10.0)
                if handle.process.is_alive():
                    LOGGER.warning(
                        "worker process still alive, terminating worker_id=%s pid=%s",
                        handle.worker_id,
                        handle.process.pid,
                    )
                    handle.process.terminate()
                    handle.process.join(timeout=5.0)
            except Exception:
                LOGGER.exception("failed to join/terminate worker_id=%s", handle.worker_id)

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


def _effective_transform_name(config: Any, run_spec: BatchflowOnlyRunSpec) -> str:
    return run_spec.transform_name or config.transform_name


def build_batchflow_only_runtime_mp(
    config: Any,
    *,
    worker_count: int,
    transform_name: str,
    scheduler_mode: str,
    trainer_feedback_weight: float,
) -> tuple[BatchflowOnlyRuntime, int]:
    cache_root = config.tmp_dir / f"batchflow_only_cache_{time.strftime('%Y%m%d_%H%M%S')}"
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
            scheduling_mode=scheduler_mode,
            # trainer_feedback_weight=trainer_feedback_weight,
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

    ctx = mp.get_context("spawn")
    worker_handles: list[WorkerProcessHandle] = []

    for i in range(worker_count):
        worker_id = f"batchflow-mp-worker-{i}"
        fetch_port = config.batchflow_worker_fetch_ports_start + i
        stop_event = ctx.Event()

        worker_cfg = WorkerProcessConfig(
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
            args=(worker_cfg, stop_event),
            daemon=False,
            name=worker_id,
        )
        proc.start()

        worker_handles.append(
            WorkerProcessHandle(
                process=proc,
                stop_event=stop_event,
                worker_id=worker_id,
                fetch_port=fetch_port,
            )
        )

    time.sleep(1.0)

    runtime = BatchflowOnlyRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        worker_handles=worker_handles,
        store=store,
        cache_root=cache_root,
    )
    return runtime, num_classes


def run_batchflow_only_single_job(
    *,
    config: Any,
    run_spec: BatchflowOnlyRunSpec,
    num_classes: int,
) -> BatchflowOnlyRunResult:
    set_seed(config.seed)

    device, use_amp = resolve_device_and_amp(config)
    job_spec = run_spec.job_spec
    transform_name = _effective_transform_name(config, run_spec)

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
        "system": "batchflow",
        "run_name": run_spec.run_name,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "pytorch_num_workers": 0,
        "pytorch_persistent_workers": 0,
        "batchflow_worker_count": run_spec.batchflow_worker_count,
        "transform_name": transform_name,
        "scheduler_mode": run_spec.scheduler_mode,
        "trainer_feedback_weight": run_spec.trainer_feedback_weight,
        "device": str(device),
        "use_amp": int(use_amp),
        "worker_launch_mode": "multiprocessing",
    }

    step_rows, summary = run_training_loop(
        mode=run_spec.run_name,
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
        progress_desc=run_spec.run_name,
        progress_leave=False,
    )

    return BatchflowOnlyRunResult(
        step_rows=step_rows,
        summary_row=summary,
    )


def print_summary(summary: dict[str, Any]) -> None:
    keys = [
        "mode",
        "model_name",
        "transform_name",
        "scheduler_mode",
        "batchflow_worker_count",
        "samples_per_sec",
        "avg_data_time_sec",
        "avg_compute_time_sec",
        "data_bottleneck_percent",
        "avg_batchflow_fetch_time_sec",
        "avg_batchflow_planner_wait_total_time_sec",
        "avg_batchflow_planner_pending_polls",
        "device",
        "use_amp",
        "worker_launch_mode",
    ]
    pretty = ", ".join(f"{k}={summary.get(k)}" for k in keys if k in summary)
    LOGGER.info("summary: %s", pretty)


def main() -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    config = replace(
        _base_config(),
        selected_systems=("batchflow",),
        num_steps=100,
        warmup_steps=10,
        batch_size=128,
        device="auto",   # "auto" | "cpu" | "cuda" | "cuda:0"
        use_amp=None,    # None => auto-enable AMP on CUDA
    )

    run_specs: list[BatchflowOnlyRunSpec] = [
        BatchflowOnlyRunSpec(
            run_name="bf_resnet18_w4_adaptive_mp",
            job_spec=JobSpec(
                job_name="bf_resnet18_w4_adaptive_mp",
                system="batchflow",
                compute_mode="real_model",
                model_name="resnet18",
            ),
            transform_name="imagenet_train",
            batchflow_worker_count=4,
            scheduler_mode="planner_adaptive",
            trainer_feedback_weight=100.0,
        )
    ]

    out_dir = Path("results") / "run_batchflow_only_mp"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting multiprocessing batchflow-only run_id=%s timestamp=%s", run_id, run_timestamp)

    for run_spec in run_specs:
        transform_name = _effective_transform_name(config, run_spec)

        LOGGER.info(
            "starting batchflow-only MP run=%s model=%s transform=%s workers=%s scheduler=%s",
            run_spec.run_name,
            run_spec.job_spec.model_name,
            transform_name,
            run_spec.batchflow_worker_count,
            run_spec.scheduler_mode,
        )

        runtime, num_classes = build_batchflow_only_runtime_mp(
            config,
            worker_count=run_spec.batchflow_worker_count,
            transform_name=transform_name,
            scheduler_mode=run_spec.scheduler_mode,
            trainer_feedback_weight=run_spec.trainer_feedback_weight,
        )
        try:
            result = run_batchflow_only_single_job(
                config=config,
                run_spec=run_spec,
                num_classes=num_classes,
            )
        finally:
            runtime.shutdown()

        for row in result.step_rows:
            row["run_id"] = run_id
            row["run_timestamp"] = run_timestamp
            row["experiment_name"] = "batchflow_only_sandbox_mp"
            row["experiment_config_name"] = "batchflow_only_sandbox_mp"
            row["selected_systems"] = "batchflow"

        summary = dict(result.summary_row)
        summary["run_id"] = run_id
        summary["run_timestamp"] = run_timestamp
        summary["experiment_name"] = "batchflow_only_sandbox_mp"
        summary["experiment_config_name"] = "batchflow_only_sandbox_mp"
        summary["selected_systems"] = "batchflow"

        writers.log_step_rows(result.step_rows)
        writers.log_summary_row(summary)
        writers.flush()

        print_summary(summary)
        LOGGER.info("finished batchflow-only MP run=%s", run_spec.run_name)

    writers.close()
    LOGGER.info("all multiprocessing batchflow-only runs complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()