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


def build_batchflow_dataset(
    *,
    batchflow_config: BatchflowSystemConfig,
    workload_config: WorkloadConfig,
) -> BatchFlowIterableDataset:
    return BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=batchflow_config.planner_addr,
            job_id="",
            dataset_id=workload_config.dataset_name,
            dataset_version=workload_config.dataset_version,
            pipeline_id=f"imagefolder-{workload_config.transform_name}",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=workload_config.batch_size,
            drop_last=workload_config.drop_last,
            shuffle=workload_config.shuffle,
            seed=workload_config.seed,
            lookahead_batches=batchflow_config.planner_lookahead_default,
            request_poll_interval_seconds=batchflow_config.torch_dataset_request_poll_interval_seconds,
            fetch_timeout_seconds=batchflow_config.torch_dataset_fetch_timeout_seconds,
            planner_timeout_seconds=batchflow_config.torch_dataset_planner_timeout_seconds,
            prefetch_batches=batchflow_config.torch_dataset_prefetch_batches,
            queue_get_timeout_seconds=batchflow_config.torch_dataset_queue_get_timeout_seconds,
            pin_memory=batchflow_config.torch_dataset_pin_memory,
        )
    )


def _make_worker(
    *,
    worker_index: int,
    batchflow_config: BatchflowSystemConfig,
    workload_config: WorkloadConfig,
    cache_root: Path,
):
    return make_default_worker(
        planner_addr=batchflow_config.planner_addr,
        cache_root=str(cache_root),
        worker_id=f"single-worker-{worker_index}",
        fetch_host=batchflow_config.planner_host,
        fetch_port=batchflow_config.worker_fetch_ports_start + worker_index,
        s3_threads=batchflow_config.worker_s3_fetch_threads,
        decode_transform_threads=batchflow_config.worker_decode_transform_threads,
        poll_interval_seconds=batchflow_config.worker_poll_interval_seconds,
        transient_storage_backend=batchflow_config.worker_transient_storage_backend,
    )


def _worker_process_main(
    worker_index: int,
    batchflow_config: BatchflowSystemConfig,
    workload_config: WorkloadConfig,
    cache_root: str,
) -> None:
    worker = _make_worker(
        worker_index=worker_index,
        batchflow_config=batchflow_config,
        workload_config=workload_config,
        cache_root=Path(cache_root) if batchflow_config.worker_transient_storage_backend == "disk" else Path(cache_root) / f"worker-{worker_index}",
    )
    worker.start()
    try:
        while True:
            time.sleep(3600)
    finally:
        worker.stop()


def start_batchflow_runtime(
    *,
    batchflow_config: BatchflowSystemConfig,
    workload_config: WorkloadConfig,
    manifest,
    cache_root: Path = Path("batchflow_cache"),
) -> BatchflowRuntime:
    
    store = PlannerStore()

    batch_planner = RollingBatchPlanner(
        lookahead_default=batchflow_config.planner_lookahead_default,
    )

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=batchflow_config.scheduler_lookahead_candidate_window,
            reusable_reuse_threshold=batchflow_config.scheduler_reusable_reuse_threshold,
            reusable_cost_threshold=batchflow_config.scheduler_reusable_cost_threshold,
            ready_ahead_target=batchflow_config.scheduler_ready_ahead_target,
            scheduling_mode=batchflow_config.scheduler_mode,
            trainer_feedback_weight=batchflow_config.scheduling_trainer_feedback_weight,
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
        host=batchflow_config.planner_host,
        port=batchflow_config.planner_port,
        max_workers=batchflow_config.planner_grpc_max_workers,
    )

    workers: list[Any] = []
    worker_processes: list[mp.Process] = []

    if batchflow_config.worker_launch_mode == "thread":
        for i in range(batchflow_config.worker_count):
            worker = _make_worker(
                worker_index=i,
                batchflow_config=batchflow_config,
                workload_config=workload_config,
                cache_root=cache_root if batchflow_config.worker_transient_storage_backend == "disk" else cache_root / f"worker-{i}",
            )
            workers.append(worker)

        for worker in workers:
            worker.start()

    elif batchflow_config.worker_launch_mode == "process":
        ctx = mp.get_context("spawn")
        for i in range(batchflow_config.worker_count):
            proc = ctx.Process(
                target=_worker_process_main,
                args=(i, batchflow_config, workload_config, str(cache_root)),
                name=f"batchflow-worker-{i}",
                daemon=True,
            )
            proc.start()
            worker_processes.append(proc)
    else:
        raise ValueError(f"Unknown worker_launch_mode={batchflow_config.worker_launch_mode!r}")

    time.sleep(0.5)

    return BatchflowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        worker_processes=worker_processes,
        store=store,
        cache_root=cache_root,
        worker_launch_mode=batchflow_config.worker_launch_mode,
    )


def run_batchflow_experiment(
    *,
    workload_config: WorkloadConfig,
    execution_config: ExecutionConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str = "batchflow",
    pretrained: bool = False,
) -> dict[str, Any]:
    set_seed(workload_config.seed)

    device, use_amp = resolve_device_and_amp(
        execution_config.device,
        execution_config.use_amp,
    )

    manifest = build_s3_imagefolder_manifest(
        dataset_id=workload_config.dataset_name,
        dataset_version=workload_config.dataset_version,
        prefix_uri=workload_config.dataset_uri,
        split=workload_config.split,
        transform_name=workload_config.transform_name,
    )

    runtime = start_batchflow_runtime(
        batchflow_config=batchflow_config,
        workload_config=workload_config,
        manifest=manifest,
    )

    dataset = build_batchflow_dataset(
        batchflow_config=batchflow_config,
        workload_config=workload_config,
    )

    # loader = DataLoader(
    #     dataset,
    #     batch_size=None,
    #     num_workers=1,
    #     pin_memory=(device.type == "cuda"),
    # )






    num_classes = getattr(manifest, "num_classes", None)

    model = build_model(
        workload_config.model_name,
        num_classes=num_classes,
        pretrained=pretrained).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=workload_config.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    try:
        step_rows, summary_row = run_training_loop(
            mode=run_name,
            batch_iter=dataset,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            num_steps=workload_config.num_steps,
            warmup_steps=workload_config.warmup_steps,
            # extra_summary={
            #     "system": "batchflow",
            #     "run_name": run_name,
            #     "model_name": workload_config.model_name,
            #     "transform_name": workload_config.transform_name,
            #     "pytorch_num_workers": 0,
            #     "batchflow_worker_count": batchflow_config.worker_count,
            # },
            device=device,
            use_amp=use_amp,
            show_progress=True,
            progress_desc=run_name,
        )
    finally:
        runtime.stop()

    return {
        "runner": "batchflow",
        "workload": workload_config.to_dict,
        "system": batchflow_config.to_dict,
        "execution": execution_config.to_dict,
        "metrics": {
            "step_rows": step_rows,
            "summary_row": summary_row,
        },
    }