from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from batchflow.experiments.common.job_types import JobSpec
from batchflow.experiments.common.model_zoo import build_model
from batchflow.experiments.common.runner_core import run_training_loop, set_seed
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker


@dataclass(frozen=True)
class SingleJobRunResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass
class SingleJobBatchFlowRuntime:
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
                pass

        try:
            self.planner_service.shutdown()
        except Exception:
            pass

        try:
            self.planner_server.stop(0)
        except Exception:
            pass

        if self.cache_root.exists():
            shutil.rmtree(self.cache_root, ignore_errors=True)


def build_single_job_batchflow_runtime(
    config: Any,
    *,
    worker_count: int,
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
            ready_ahead_target=getattr(config, "scheduler_ready_ahead_target", 8),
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
    for i in range(worker_count):
        worker = make_default_worker(
            planner_addr=config.planner_addr,
            cache_root=str(cache_root),
            worker_id=f"single-worker-{i}",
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

    runtime = SingleJobBatchFlowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        store=store,
        cache_root=cache_root,
    )
    return runtime, num_classes


def run_pytorch_single_job(
    *,
    config: Any,
    job_spec: JobSpec,
    pytorch_num_workers: int = 0,
    pytorch_persistent_workers: bool = False,
) -> SingleJobRunResult:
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
    num_classes = len(dataset.class_to_idx)

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=pytorch_num_workers,
        persistent_workers=(
            pytorch_persistent_workers if pytorch_num_workers > 0 else False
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

    simulated_compute_time_ms = (
        job_spec.simulated_compute_time_ms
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
        "transform_name": config.transform_name,
        "simulated_processing_delay_ms": config.simulated_processing_delay_ms,
        "planner_materializations": 0,
        "planner_reusable_hits": 0,
        "planner_transient_hits": 0,
        "planner_pending_responses": 0,
    }

    step_rows, summary = run_training_loop(
        mode=job_spec.job_name,
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=config.num_steps,
        warmup_steps=config.warmup_steps,
        simulated_compute_time_ms=simulated_compute_time_ms,
        extra_summary=extra,
    )
    return SingleJobRunResult(step_rows=step_rows, summary_row=summary)


def run_batchflow_single_job(
    *,
    config: Any,
    job_spec: JobSpec,
    worker_count: int,
    num_classes: int,
) -> SingleJobRunResult:
    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=config.planner_addr,
            job_id="",
            dataset_id=config.dataset_name,
            dataset_version=config.dataset_version,
            pipeline_id=f"imagefolder-{config.transform_name}",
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

    simulated_compute_time_ms = (
        job_spec.simulated_compute_time_ms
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
        "transform_name": config.transform_name,
        # "simulated_processing_delay_ms": config.simulated_processing_delay_ms,
        "planner_materializations": 0,
        "planner_reusable_hits": 0,
        "planner_transient_hits": 0,
        "planner_pending_responses": 0,
    }

    step_rows, summary = run_training_loop(
        mode=job_spec.job_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=config.num_steps,
        warmup_steps=config.warmup_steps,
        simulated_compute_time_ms=simulated_compute_time_ms,
        extra_summary=extra,
    )

    return SingleJobRunResult(step_rows=step_rows, summary_row=summary)