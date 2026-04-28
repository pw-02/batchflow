from __future__ import annotations

import logging
import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from batchflow.deployment.runtime_resolver import resolve_batchflow_deployment
from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest
from batchflow.trainer.pytorch_dataset_mp import BatchFlowIterableDataset, BatchFlowTorchConfig

from experiments.common.model_zoo import build_model
from experiments.runners.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)
from experiments.config.types import (
    BatchflowClientConfig,
    BatchflowDeploymentConfig,
    BatchflowSystemConfig,
    JobConfig,
)

LOGGER = logging.getLogger("experiments.runners.batchflow_runner")


@dataclass(frozen=True)
class BatchflowJobResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass(frozen=True)
class BatchflowRunResult:
    per_job_results: dict[str, BatchflowJobResult]


def _default_batchflow_client() -> BatchflowClientConfig:
    return BatchflowClientConfig()


def _get_batchflow_client(job_config: JobConfig) -> BatchflowClientConfig:
    return job_config.batchflow_client or _default_batchflow_client()


def _build_manifest(job_config: JobConfig):
    return build_s3_imagefolder_manifest(
        dataset_id=job_config.dataset_name,
        dataset_version=job_config.dataset_version,
        prefix_uri=job_config.dataset_uri,
        split=job_config.split,
        transform_name=job_config.transform_name,
    )


def build_batchflow_dataset(
    *,
    coordinator_addr: str,
    batchflow_config: BatchflowSystemConfig,
    job_config: JobConfig,
) -> BatchFlowIterableDataset:
    client = _get_batchflow_client(job_config)

    return BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            coordinator_addr=coordinator_addr,
            job_id="",
            dataset_id=job_config.dataset_name,
            dataset_version=job_config.dataset_version,
            pipeline_id=f"imagefolder-{job_config.transform_name}",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=job_config.batch_size,
            drop_last=job_config.drop_last,
            shuffle=job_config.shuffle,
            seed=job_config.seed,
            lookahead_batches=batchflow_config.coordinator_lookahead_default,
            request_poll_interval_seconds=client.request_poll_interval_seconds,
            fetch_timeout_seconds=client.fetch_timeout_seconds,
            coordinator_timeout_seconds=client.coordinator_timeout_seconds,
            prefetch_batches=client.prefetch_batches,
            queue_get_timeout_seconds=client.queue_get_timeout_seconds,
            pin_memory=client.pin_memory,
        )
    )


def _resolve_job_device_amp(job_config: JobConfig) -> tuple[torch.device, bool]:
    return resolve_device_and_amp(job_config.device, job_config.use_amp)


def _validate_shared_runtime_jobs(job_configs: tuple[JobConfig, ...]) -> None:
    if not job_configs:
        return

    first = job_configs[0]

    for idx, job in enumerate(job_configs[1:], start=1):
        if job.dataset_name != first.dataset_name:
            raise ValueError(
                f"all batchflow jobs must share dataset_name for one shared runtime; "
                f"job0={first.dataset_name!r}, job{idx}={job.dataset_name!r}"
            )
        if job.dataset_version != first.dataset_version:
            raise ValueError(
                f"all batchflow jobs must share dataset_version for one shared runtime; "
                f"job0={first.dataset_version!r}, job{idx}={job.dataset_version!r}"
            )
        if job.dataset_uri != first.dataset_uri:
            raise ValueError(
                f"all batchflow jobs must share dataset_uri for one shared runtime; "
                f"job0={first.dataset_uri!r}, job{idx}={job.dataset_uri!r}"
            )
        if job.split != first.split:
            raise ValueError(
                f"all batchflow jobs must share split for one shared runtime; "
                f"job0={first.split!r}, job{idx}={job.split!r}"
            )
        if job.region_name != first.region_name:
            raise ValueError(
                f"all batchflow jobs must share region_name for one shared runtime; "
                f"job0={first.region_name!r}, job{idx}={job.region_name!r}"
            )
        if job.transform_name != first.transform_name:
            raise ValueError(
                f"all batchflow jobs must share transform_name for one shared runtime; "
                f"job0={first.transform_name!r}, job{idx}={job.transform_name!r}"
            )


def _run_batchflow_job(
    *,
    coordinator_addr: str,
    job_config: JobConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    pretrained: bool = False,
    show_progress: bool = False,
    extra_summary: dict[str, Any] | None = None,
) -> BatchflowJobResult:
    set_seed(job_config.seed)

    device, use_amp = _resolve_job_device_amp(job_config)

    dataset = build_batchflow_dataset(
        coordinator_addr=coordinator_addr,
        batchflow_config=batchflow_config,
        job_config=job_config,
    )

    manifest = _build_manifest(job_config)
    num_classes = getattr(manifest, "num_classes", None)

    model = build_model(
        job_config.model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=job_config.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    step_rows, summary_row = run_training_loop(
        mode=run_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=job_config.num_steps,
        warmup_steps=job_config.warmup_steps,
        simulated_compute_time_s=job_config.simulated_compute_time_s,
        extra_summary=extra_summary,
        device=device,
        use_amp=use_amp,
        show_progress=show_progress,
        progress_desc=run_name,
    )

    return BatchflowJobResult(
        step_rows=step_rows,
        summary_row=summary_row,
    )


def _job_process_main(
    *,
    result_queue,
    coordinator_addr: str,
    job_config: JobConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    job_idx: int,
    pretrained: bool,
) -> None:
    try:
        result = _run_batchflow_job(
            coordinator_addr=coordinator_addr,
            job_config=job_config,
            batchflow_config=batchflow_config,
            run_name=run_name,
            pretrained=pretrained,
            show_progress=False,
            extra_summary={
                "system": "batchflow",
                "run_name": run_name,
                "job_name": job_config.name,
                "job_index": job_idx,
                "model_name": job_config.model_name,
                "transform_name": job_config.transform_name,
                "batchflow_worker_count": batchflow_config.worker_count,
                "scheduler_mode": batchflow_config.scheduler_mode,
                "scheduling_trainer_bottleneck_weight": batchflow_config.scheduling_trainer_bottleneck_weight,
                "assigned_device": job_config.device,
                "assigned_use_amp": job_config.use_amp,
                "coordinator_addr": coordinator_addr,
            },
        )
        result_queue.put(
            {
                "ok": True,
                "run_name": run_name,
                "result": result,
            }
        )
    except BaseException:
        result_queue.put(
            {
                "ok": False,
                "run_name": run_name,
                "error": traceback.format_exc(),
            }
        )


def run_batchflow_jobs(
    *,
    job_configs: tuple[JobConfig, ...],
    batchflow_config: BatchflowSystemConfig,
    deployment_config: BatchflowDeploymentConfig,
    run_name: str,
    pretrained: bool = False,
) -> BatchflowRunResult:
    if not job_configs:
        return BatchflowRunResult(per_job_results={})

    _validate_shared_runtime_jobs(job_configs)

    shared_job = job_configs[0]
    manifest = _build_manifest(shared_job)

    deployment_handle = resolve_batchflow_deployment(
        deployment_config=deployment_config,
        batchflow_config=batchflow_config,
        dataset_job_config=shared_job,
        manifest=manifest,
    )

    coordinator_addr = deployment_handle.coordinator_addr

    try:
        if len(job_configs) == 1:
            job = job_configs[0]
            job_run_name = run_name or job.name

            result = _run_batchflow_job(
                coordinator_addr=coordinator_addr,
                job_config=job,
                batchflow_config=batchflow_config,
                run_name=job_run_name,
                pretrained=pretrained,
                show_progress=True,
                extra_summary={
                    "system": "batchflow",
                    "run_name": job_run_name,
                    "job_name": job.name,
                    "job_index": 0,
                    "model_name": job.model_name,
                    "transform_name": job.transform_name,
                    "batchflow_worker_count": batchflow_config.worker_count,
                    "scheduler_mode": batchflow_config.scheduler_mode,
                    "scheduling_trainer_bottleneck_weight": batchflow_config.scheduling_trainer_bottleneck_weight,
                    "assigned_device": job.device,
                    "assigned_use_amp": job.use_amp,
                    "coordinator_addr": coordinator_addr,
                },
            )

            return BatchflowRunResult(
                per_job_results={job_run_name: result}
            )

        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        processes: list[mp.Process] = []

        for job_idx, job_config in enumerate(job_configs):
            job_run_name = f"{run_name}_job{job_idx}_{job_config.name}"

            proc = ctx.Process(
                target=_job_process_main,
                kwargs={
                    "result_queue": result_queue,
                    "coordinator_addr": coordinator_addr,
                    "job_config": job_config,
                    "batchflow_config": batchflow_config,
                    "run_name": job_run_name,
                    "job_idx": job_idx,
                    "pretrained": pretrained,
                },
                name=job_run_name,
                daemon=False,
            )
            proc.start()
            processes.append(proc)

        results: dict[str, BatchflowJobResult] = {}
        errors: list[str] = []

        try:
            for _ in processes:
                msg = result_queue.get()
                if msg["ok"]:
                    result: BatchflowJobResult = msg["result"]
                    results[result.summary_row["run_name"]] = result
                else:
                    errors.append(msg["error"])
        finally:
            for proc in processes:
                proc.join(timeout=10.0)
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)

        if errors:
            raise RuntimeError(
                "one or more batchflow job subprocesses failed:\n\n"
                + "\n\n".join(errors)
            )

        return BatchflowRunResult(per_job_results=results)

    finally:
        deployment_handle.stop()