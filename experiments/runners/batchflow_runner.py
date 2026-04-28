from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import traceback
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest
from batchflow.trainer.pytorch_dataset import (
    BatchFlowIterableDataset,
    BatchFlowTorchConfig,
)
from experiments.common.model_zoo import build_model
from experiments.config.types import BatchflowClientConfig, JobConfig
from experiments.runners.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)

LOGGER = logging.getLogger("experiments.runners.batchflow_runner")


@dataclass(frozen=True)
class BatchflowJobResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass(frozen=True)
class BatchflowRunResult:
    per_job_results: dict[str, BatchflowJobResult]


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
    job_config: JobConfig,
    client_config: BatchflowClientConfig,
    job_index: int,
    world_size: int,
) -> BatchFlowIterableDataset:
    return BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            coordinator_addr=client_config.coordinator_addr,
            job_id="",
            dataset_id=job_config.dataset_name,
            dataset_version=job_config.dataset_version,
            pipeline_id=f"imagefolder-{job_config.transform_name}",
            pipeline_version="v1",
            epoch=0,
            rank=job_index,
            world_size=world_size,
            batch_size=job_config.batch_size,
            drop_last=job_config.drop_last,
            shuffle=job_config.shuffle,
            seed=job_config.seed,
            lookahead_batches=client_config.prefetch_batches,
            request_poll_interval_seconds=client_config.request_poll_interval_seconds,
            fetch_timeout_seconds=client_config.fetch_timeout_seconds,
            coordinator_timeout_seconds=client_config.coordinator_timeout_seconds,
            prefetch_batches=client_config.prefetch_batches,
            queue_get_timeout_seconds=client_config.queue_get_timeout_seconds,
            pin_memory=client_config.pin_memory,
        )
    )


def _run_batchflow_job(
    *,
    job_config: JobConfig,
    client_config: BatchflowClientConfig,
    run_name: str,
    job_index: int,
    world_size: int,
    pretrained: bool = False,
    show_progress: bool = False,
) -> BatchflowJobResult:
    set_seed(job_config.seed)

    device, use_amp = resolve_device_and_amp(
        job_config.device,
        job_config.use_amp,
    )

    dataset = build_batchflow_dataset(
        job_config=job_config,
        client_config=client_config,
        job_index=job_index,
        world_size=world_size,
    )

    manifest = _build_manifest(job_config)
    num_classes = int(manifest.metadata.get("num_classes", 1000))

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
        mode="batchflow",
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=job_config.num_steps,
        warmup_steps=job_config.warmup_steps,
        simulated_compute_time_s=job_config.simulated_compute_time_s,
        extra_summary={
            "system": "batchflow",
            "run_name": run_name,
            "job_name": job_config.name,
            "job_index": job_index,
            "model_name": job_config.model_name,
            "transform_name": job_config.transform_name,
            "dataset_name": job_config.dataset_name,
            "dataset_version": job_config.dataset_version,
            "dataset_uri": job_config.dataset_uri,
            "split": job_config.split,
            "coordinator_addr": client_config.coordinator_addr,
            "prefetch_batches": client_config.prefetch_batches,
            "request_poll_interval_seconds": client_config.request_poll_interval_seconds,
            "fetch_timeout_seconds": client_config.fetch_timeout_seconds,
            "coordinator_timeout_seconds": client_config.coordinator_timeout_seconds,
            "queue_get_timeout_seconds": client_config.queue_get_timeout_seconds,
            "pin_memory": client_config.pin_memory,
            "assigned_device": str(device),
            "assigned_use_amp": use_amp,
        },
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
    result_queue: mp.Queue,
    job_config: JobConfig,
    client_config: BatchflowClientConfig,
    run_name: str,
    job_index: int,
    world_size: int,
    pretrained: bool,
) -> None:
    try:
        result = _run_batchflow_job(
            job_config=job_config,
            client_config=client_config,
            run_name=run_name,
            job_index=job_index,
            world_size=world_size,
            pretrained=pretrained,
            show_progress=False,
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


def _collect_process_results(
    *,
    processes: list[mp.Process],
    result_queue: mp.Queue,
) -> dict[str, BatchflowJobResult]:
    results: dict[str, BatchflowJobResult] = {}
    errors: list[str] = []
    remaining = len(processes)

    while remaining > 0:
        try:
            msg = result_queue.get(timeout=1.0)
        except queue.Empty:
            dead_without_result = [
                proc
                for proc in processes
                if not proc.is_alive() and proc.exitcode not in (None, 0)
            ]

            if dead_without_result:
                for proc in dead_without_result:
                    errors.append(
                        f"process {proc.name} exited with code {proc.exitcode} "
                        "before returning a result"
                    )
                break

            continue

        remaining -= 1

        if msg["ok"]:
            result: BatchflowJobResult = msg["result"]
            results[str(msg["run_name"])] = result
        else:
            errors.append(str(msg["error"]))

    for proc in processes:
        proc.join(timeout=10.0)

    for proc in processes:
        if proc.is_alive():
            LOGGER.warning("terminating hung batchflow job process name=%s", proc.name)
            proc.terminate()
            proc.join(timeout=5.0)

        if proc.is_alive():
            LOGGER.warning("killing hung batchflow job process name=%s", proc.name)
            proc.kill()
            proc.join(timeout=5.0)

    if errors:
        raise RuntimeError(
            "one or more batchflow job subprocesses failed:\n\n"
            + "\n\n".join(errors)
        )

    return results


def run_batchflow_jobs(
    *,
    job_configs: tuple[JobConfig, ...],
    batchflow_client_config: BatchflowClientConfig,
    run_name: str,
    pretrained: bool = False,
) -> BatchflowRunResult:
    if not job_configs:
        return BatchflowRunResult(per_job_results={})

    if len(job_configs) == 1:
        job_config = job_configs[0]
        job_run_name = run_name or job_config.name

        result = _run_batchflow_job(
            job_config=job_config,
            client_config=batchflow_client_config,
            run_name=job_run_name,
            job_index=0,
            world_size=1,
            pretrained=pretrained,
            show_progress=True,
        )

        return BatchflowRunResult(
            per_job_results={job_run_name: result}
        )

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes: list[mp.Process] = []
    world_size = len(job_configs)

    for job_index, job_config in enumerate(job_configs):
        job_run_name = f"{run_name}_job{job_index}_{job_config.name}"

        proc = ctx.Process(
            target=_job_process_main,
            kwargs={
                "result_queue": result_queue,
                "job_config": job_config,
                "client_config": batchflow_client_config,
                "run_name": job_run_name,
                "job_index": job_index,
                "world_size": world_size,
                "pretrained": pretrained,
            },
            name=job_run_name,
            daemon=False,
        )

        proc.start()
        processes.append(proc)

    results = _collect_process_results(
        processes=processes,
        result_queue=result_queue,
    )

    return BatchflowRunResult(
        per_job_results=results,
    )