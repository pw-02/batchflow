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

from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker

from experiments.common.model_zoo import build_model
from experiments.common.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)

LOGGER = logging.getLogger("experiments.runners.batchflow_runner")


@dataclass(frozen=True)
class RunResult:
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
    process: Any
    stop_event: Any
    worker_id: str
    fetch_port: int


@dataclass
class BatchflowRuntime:
    planner_service: PlannerService
    planner_server: Any
    store: PlannerStore
    cache_root: Path
    worker_launch_mode: str
    workers: list[Any]
    worker_processes: list[WorkerProcessHandle]

    def shutdown(self) -> None:
        if self.worker_launch_mode == "process":
            for handle in self.worker_processes:
                try:
                    handle.stop_event.set()
                except Exception:
                    LOGGER.exception("failed to signal worker process stop")

            for handle in self.worker_processes:
                try:
                    handle.process.join(timeout=10.0)
                    if handle.process.is_alive():
                        handle.process.terminate()
                        handle.process.join(timeout=5.0)
                except Exception:
                    LOGGER.exception("failed to stop worker process")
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


def _worker_process_main(cfg: WorkerProcessConfig, stop_event: Any) -> None:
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

    try:
        worker.start()
        while not stop_event.is_set():
            time.sleep(0.25)
    finally:
        try:
            worker.stop()
        except Exception:
            LOGGER.exception("failed to stop worker process cleanly")


def launch_batchflow_runtime(
    *,
    workload,
    execution,
    system,
) -> tuple[BatchflowRuntime, int]:
    cache_root = execution.tmp_dir / f"batchflow_cache_{time.strftime('%Y%m%d_%H%M%S')}"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=workload.dataset_name,
        dataset_version=workload.dataset_version,
        prefix_uri=workload.dataset_uri,
        split=workload.split,
        region_name=workload.region_name,
        extra_sample_metadata={
            "transform_name": workload.transform_name,
            "simulated_processing_delay_ms": str(workload.simulated_processing_delay_ms),
        },
    )
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    store = PlannerStore()

    batch_planner = RollingBatchPlanner(
        lookahead_default=system.batchflow_lookahead_batches
    )

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=system.scheduler_ready_ahead_target,
            scheduling_mode=system.scheduler_mode,
            trainer_feedback_weight=system.trainer_feedback_weight,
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
        host=system.planner_host,
        port=system.planner_port,
        max_workers=8,
    )

    workers: list[Any] = []
    worker_processes: list[WorkerProcessHandle] = []

    if system.worker_launch_mode == "process":
        ctx = mp.get_context("spawn")
        for i in range(system.batchflow_worker_count):
            worker_id = f"batchflow-worker-{i}"
            fetch_port = system.batchflow_worker_fetch_ports_start + i
            stop_event = ctx.Event()

            proc_cfg = WorkerProcessConfig(
                planner_addr=system.planner_addr,
                cache_root=str(cache_root),
                worker_id=worker_id,
                fetch_host="127.0.0.1",
                fetch_port=fetch_port,
                transform_name=workload.transform_name,
                simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
                enable_simulated_delay=False,
                records_per_second=0.0,
                s3_threads=system.batchflow_s3_threads,
                decode_transform_threads=system.batchflow_decode_transform_threads,
                poll_interval_seconds=system.batchflow_worker_poll_interval_seconds,
                transient_storage_backend=system.transient_storage_backend,
            )

            proc = ctx.Process(
                target=_worker_process_main,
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
        for i in range(system.batchflow_worker_count):
            worker = make_default_worker(
                planner_addr=system.planner_addr,
                cache_root=str(cache_root),
                worker_id=f"batchflow-worker-{i}",
                fetch_host="127.0.0.1",
                fetch_port=system.batchflow_worker_fetch_ports_start + i,
                transform_name=workload.transform_name,
                simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
                enable_simulated_delay=False,
                records_per_second=0.0,
                s3_threads=system.batchflow_s3_threads,
                decode_transform_threads=system.batchflow_decode_transform_threads,
                poll_interval_seconds=system.batchflow_worker_poll_interval_seconds,
                transient_storage_backend=system.transient_storage_backend,
            )
            workers.append(worker)

        for worker in workers:
            worker.start()

    LOGGER.info(f"Launched batchflow runtime with {len(workers)} in-process workers and {len(worker_processes)} worker processes, waiting for workers to be ready...")
    time.sleep(30 if system.worker_launch_mode == "process" else 2)

    runtime = BatchflowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        store=store,
        cache_root=cache_root,
        worker_launch_mode=system.worker_launch_mode,
        workers=workers,
        worker_processes=worker_processes,
    )
    return runtime, num_classes


def run_batchflow_single_job(
    *,
    workload,
    execution,
    system,
    run_name: str,
    num_classes: int,
    pretrained: bool = False,
) -> RunResult:
    set_seed(workload.seed)

    device, use_amp = resolve_device_and_amp(execution)

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=system.planner_addr,
            job_id="",
            dataset_id=workload.dataset_name,
            dataset_version=workload.dataset_version,
            pipeline_id=f"imagefolder-{workload.transform_name}",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=workload.batch_size,
            drop_last=False,
            shuffle=True,
            seed=workload.seed,
            lookahead_batches=system.batchflow_lookahead_batches,
            request_poll_interval_seconds=0.05,
            fetch_timeout_seconds=30.0,
            planner_timeout_seconds=50.0,
            prefetch_batches=system.batchflow_prefetch_batches,
            queue_get_timeout_seconds=0.5,
        )
    )

    model = build_model(
        workload.model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=workload.learning_rate)
    criterion = nn.CrossEntropyLoss()

    step_rows, summary = run_training_loop(
        mode=run_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=workload.num_steps,
        warmup_steps=workload.warmup_steps,
        extra_summary={
            "system": "batchflow",
            "run_name": run_name,
            "model_name": workload.model_name,
            "transform_name": workload.transform_name,
            "batchflow_worker_count": system.batchflow_worker_count,
            "scheduler_mode": system.scheduler_mode,
            "trainer_feedback_weight": system.trainer_feedback_weight,
            "worker_launch_mode": system.worker_launch_mode,
        },
        device=device,
        use_amp=use_amp,
        show_progress=True,
        progress_desc=run_name,
    )

    return RunResult(step_rows=step_rows, summary_row=summary)