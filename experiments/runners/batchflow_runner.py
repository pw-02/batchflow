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
from experiments.config.types import (
    BatchflowDatasetRuntimeConfig,
    BatchflowSystemConfig,
    ExecutionConfig,
    WorkloadConfig,
)

LOGGER = logging.getLogger("experiments.runners.batchflow_runner")


@dataclass
class BatchflowRuntime:
    planner_service: Any
    planner_server: Any
    workers: list[Any]
    worker_processes: list[mp.Process]
    store: PlannerStore
    cache_root: Path
    worker_launch_mode: str

    def stop(self) -> None:
        if self.worker_launch_mode == "process":
            for proc in self.worker_processes:
                if proc.is_alive():
                    proc.terminate()
            for proc in self.worker_processes:
                proc.join(timeout=5.0)
        else:
            for worker in self.workers:
                try:
                    worker.stop()
                except Exception:
                    LOGGER.exception("failed to stop worker cleanly")

        if self.planner_server is not None:
            self.planner_server.stop(0)


def build_batchflow_torch_config(
    *,
    system: BatchflowSystemConfig,
    workload: WorkloadConfig,
    runtime: BatchflowDatasetRuntimeConfig,
) -> BatchFlowTorchConfig:
    return BatchFlowTorchConfig(
        planner_addr=system.planner_addr,
        job_id=runtime.job_id,
        dataset_id=workload.dataset_name,
        dataset_version=workload.dataset_version,
        pipeline_id=f"imagefolder-{workload.transform_name}",
        pipeline_version="v1",
        epoch=runtime.epoch,
        rank=runtime.rank,
        world_size=runtime.world_size,
        batch_size=workload.batch_size,
        drop_last=workload.drop_last,
        shuffle=workload.shuffle,
        seed=workload.seed,
        lookahead_batches=system.lookahead_batches,
        request_poll_interval_seconds=system.request_poll_interval_seconds,
        fetch_timeout_seconds=system.fetch_timeout_seconds,
        planner_timeout_seconds=system.planner_timeout_seconds,
        prefetch_batches=system.prefetch_batches,
        queue_get_timeout_seconds=system.queue_get_timeout_seconds,
    )


def build_batchflow_dataset(
    *,
    system: BatchflowSystemConfig,
    workload: WorkloadConfig,
    runtime: BatchflowDatasetRuntimeConfig,
) -> BatchFlowIterableDataset:
    return BatchFlowIterableDataset(
        build_batchflow_torch_config(
            system=system,
            workload=workload,
            runtime=runtime,
        )
    )


def _make_worker(
    *,
    worker_index: int,
    system: BatchflowSystemConfig,
    workload: WorkloadConfig,
    cache_root: Path,
):
    return make_default_worker(
        planner_addr=system.planner_addr,
        cache_root=str(cache_root),
        worker_id=f"single-worker-{worker_index}",
        fetch_host="127.0.0.1",
        fetch_port=system.worker_fetch_ports_start + worker_index,
        transform_name=workload.transform_name,
        simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
        enable_simulated_delay=False,
        records_per_second=0.0,
        s3_threads=system.s3_threads,
        decode_transform_threads=system.decode_transform_threads,
        poll_interval_seconds=system.worker_poll_interval_seconds,
        transient_storage_backend=system.transient_storage_backend,
    )


def _worker_process_main(
    worker_index: int,
    system: BatchflowSystemConfig,
    workload: WorkloadConfig,
    cache_root: str,
) -> None:
    worker = _make_worker(
        worker_index=worker_index,
        system=system,
        workload=workload,
        cache_root=Path(cache_root),
    )
    worker.start()
    try:
        while True:
            time.sleep(3600)
    finally:
        worker.stop()


def start_batchflow_runtime(
    *,
    system: BatchflowSystemConfig,
    workload: WorkloadConfig,
    manifest,
    cache_root: Path,
) -> BatchflowRuntime:
    cache_root.mkdir(parents=True, exist_ok=True)

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(
        lookahead_default=system.lookahead_batches,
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
    worker_processes: list[mp.Process] = []

    if system.worker_launch_mode == "thread":
        for i in range(system.worker_count):
            worker = _make_worker(
                worker_index=i,
                system=system,
                workload=workload,
                cache_root=cache_root,
            )
            workers.append(worker)

        for worker in workers:
            worker.start()

    elif system.worker_launch_mode == "process":
        ctx = mp.get_context("spawn")
        for i in range(system.worker_count):
            proc = ctx.Process(
                target=_worker_process_main,
                args=(i, system, workload, str(cache_root)),
                name=f"batchflow-worker-{i}",
                daemon=True,
            )
            proc.start()
            worker_processes.append(proc)
    else:
        raise ValueError(
            f"Unknown worker_launch_mode={system.worker_launch_mode!r}"
        )

    time.sleep(0.5)

    return BatchflowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        worker_processes=worker_processes,
        store=store,
        cache_root=cache_root,
        worker_launch_mode=system.worker_launch_mode,
    )


def run_batchflow_experiment(
    *,
    workload: WorkloadConfig,
    system: BatchflowSystemConfig,
    execution: ExecutionConfig,
) -> dict[str, Any]:
    set_seed(workload.seed)

    device, use_amp = resolve_device_and_amp(
        execution.device,
        execution.use_amp,
    )

    cache_root = execution.tmp_dir / "batchflow_cache"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=workload.dataset_name,
        dataset_version=workload.dataset_version,
        prefix_uri=workload.dataset_uri,
        split=workload.split,
        region_name=workload.region_name,
        transform_name=workload.transform_name,
    )

    runtime = start_batchflow_runtime(
        system=system,
        workload=workload,
        manifest=manifest,
        cache_root=cache_root,
    )

    dataset_runtime = BatchflowDatasetRuntimeConfig(
        job_id="",
        epoch=0,
        rank=0,
        world_size=1,
    )

    dataset = build_batchflow_dataset(
        system=system,
        workload=workload,
        runtime=dataset_runtime,
    )

    model = build_model(
        model_name=workload.model_name,
        num_classes=getattr(manifest, "num_classes", None),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=workload.learning_rate,
    )

    loss_fn = nn.CrossEntropyLoss()

    try:
        metrics = run_training_loop(
            model=model,
            dataset=dataset,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            use_amp=use_amp,
            num_steps=workload.num_steps,
            warmup_steps=workload.warmup_steps,
        )
    finally:
        runtime.stop()

    return {
        "runner": "batchflow",
        "workload": workload.__dict__,
        "system": system.to_dict,
        "execution": execution.__dict__,
        "metrics": metrics,
    }