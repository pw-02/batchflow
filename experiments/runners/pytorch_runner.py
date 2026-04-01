from __future__ import annotations

import logging
import multiprocessing as mp
import traceback
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from experiments.common.model_zoo import build_model
from experiments.runners.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)
from experiments.config.types import (
    JobConfig,
    PytorchSystemConfig,
)

LOGGER = logging.getLogger("experiments.runners.pytorch_runner")


@dataclass(frozen=True)
class PytorchJobResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass(frozen=True)
class PytorchRunResult:
    per_job_results: dict[str, PytorchJobResult]


def build_pytorch_dataloader(
    *,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
) -> DataLoader:
    dataset = S3ImageFolderDataset(
        dataset_id=job_config.dataset_name,
        dataset_version=job_config.dataset_version,
        prefix_uri=job_config.dataset_uri,
        split=job_config.split,
        transform_name=job_config.transform_name,
        simulated_processing_delay_ms=job_config.simulated_processing_delay_ms,
    )

    persistent_workers = bool(
        pytorch_config.persistent_workers and pytorch_config.num_workers > 0
    )
    pin_memory = job_config.device.startswith("cuda")

    return DataLoader(
        dataset,
        batch_size=job_config.batch_size,
        shuffle=job_config.shuffle,
        drop_last=job_config.drop_last,
        num_workers=pytorch_config.num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )


def _resolve_job_device_amp(job_config: JobConfig) -> tuple[torch.device, bool]:
    return resolve_device_and_amp(job_config.device, job_config.use_amp)


def _run_pytorch_job(
    *,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    pretrained: bool = False,
    show_progress: bool = False,
    extra_summary: dict[str, Any] | None = None,
) -> PytorchJobResult:
    set_seed(job_config.seed)

    device, use_amp = _resolve_job_device_amp(job_config)

    dataloader = build_pytorch_dataloader(
        job_config=job_config,
        pytorch_config=pytorch_config,
    )

    num_classes = None
    dataset = dataloader.dataset
    if hasattr(dataset, "class_to_idx"):
        num_classes = len(dataset.class_to_idx)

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
        batch_iter=dataloader,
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

    return PytorchJobResult(
        step_rows=step_rows,
        summary_row=summary_row,
    )


def _job_process_main(
    *,
    result_queue,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    job_idx: int,
    pretrained: bool,
) -> None:
    try:
        result = _run_pytorch_job(
            job_config=job_config,
            pytorch_config=pytorch_config,
            run_name=run_name,
            pretrained=pretrained,
            show_progress=False,
            extra_summary={
                "system": "pytorch",
                "run_name": run_name,
                "job_name": job_config.name,
                "job_index": job_idx,
                "model_name": job_config.model_name,
                "transform_name": job_config.transform_name,
                "pytorch_num_workers": pytorch_config.num_workers,
                "assigned_device": job_config.device,
                "assigned_use_amp": job_config.use_amp,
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


def run_pytorch_jobs(
    *,
    job_configs: tuple[JobConfig, ...],
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    pretrained: bool = False,
) -> PytorchRunResult:
    if not job_configs:
        return PytorchRunResult(per_job_results={})

    if len(job_configs) == 1:
        job = job_configs[0]
        job_run_name = run_name or job.name

        result = _run_pytorch_job(
            job_config=job,
            pytorch_config=pytorch_config,
            run_name=job_run_name,
            pretrained=pretrained,
            show_progress=True,
            extra_summary={
                "system": "pytorch",
                "run_name": job_run_name,
                "job_name": job.name,
                "job_index": 0,
                "model_name": job.model_name,
                "transform_name": job.transform_name,
                "pytorch_num_workers": pytorch_config.num_workers,
                "assigned_device": job.device,
                "assigned_use_amp": job.use_amp,
            },
        )
        return PytorchRunResult(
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
                "job_config": job_config,
                "pytorch_config": pytorch_config,
                "run_name": job_run_name,
                "job_idx": job_idx,
                "pretrained": pretrained,
            },
            name=job_run_name,
            daemon=False,
        )
        proc.start()
        processes.append(proc)

    results: dict[str, PytorchJobResult] = {}
    errors: list[str] = []

    try:
        for _ in processes:
            msg = result_queue.get()
            if msg["ok"]:
                result: PytorchJobResult = msg["result"]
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
            "one or more pytorch job subprocesses failed:\n\n"
            + "\n\n".join(errors)
        )

    return PytorchRunResult(per_job_results=results)