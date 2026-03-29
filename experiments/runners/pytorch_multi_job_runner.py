from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from experiments.common.model_zoo import build_model
from experiments.common.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)

LOGGER = logging.getLogger("experiments.runners.pytorch_multi_job_runner")


@dataclass(frozen=True)
class JobRunResult:
    step_rows: list[dict[str, Any]]
    summary_row: dict[str, Any]


@dataclass(frozen=True)
class MultiJobRunResult:
    per_job_results: dict[str, JobRunResult]


class JobThread(threading.Thread):
    def __init__(self, *, name: str, target, kwargs: dict[str, Any]) -> None:
        super().__init__(name=name, daemon=True)
        self._target = target
        self._kwargs = kwargs
        self.result: JobRunResult | None = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.result = self._target(**self._kwargs)
        except BaseException as exc:
            self.error = exc


def _run_one_pytorch_job(
    *,
    job_spec,
    execution,
    system,
    run_name: str,
    job_idx: int,
    pretrained: bool = False,
) -> JobRunResult:
    workload = job_spec.workload

    job_execution = replace(
        execution,
        device=(job_spec.device if job_spec.device is not None else execution.device),
        use_amp=(job_spec.use_amp if job_spec.use_amp is not None else execution.use_amp),
    )

    set_seed(workload.seed)
    device, use_amp = resolve_device_and_amp(job_execution)

    dataset = S3ImageFolderDataset(
        dataset_id=workload.dataset_name,
        dataset_version=workload.dataset_version,
        prefix_uri=workload.dataset_uri,
        split=workload.split,
        region_name=workload.region_name,
        transform_name=workload.transform_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
        simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
    )
    num_classes = len(dataset.class_to_idx)

    loader = DataLoader(
        dataset,
        batch_size=workload.batch_size,
        shuffle=True,
        num_workers=system.num_workers,
        persistent_workers=(system.persistent_workers if system.num_workers > 0 else False),
        pin_memory=(device.type == "cuda"),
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
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=workload.num_steps,
        warmup_steps=workload.warmup_steps,
        extra_summary={
            "system": "pytorch",
            "run_name": run_name,
            "job_name": run_name,
            "job_index": job_idx,
            "model_name": workload.model_name,
            "transform_name": workload.transform_name,
            "pytorch_num_workers": system.num_workers,
            "pytorch_persistent_workers": int(system.persistent_workers),
            "batchflow_worker_count": 0,
            "assigned_device": str(device),
            "assigned_use_amp": int(use_amp),
        },
        device=device,
        use_amp=use_amp,
        show_progress=False,
    )

    return JobRunResult(step_rows=step_rows, summary_row=summary)


def run_pytorch_multi_job(
    *,
    job_specs: tuple[Any, ...],
    execution: Any,
    system: Any,
    run_name: str,
) -> MultiJobRunResult:
    threads: list[JobThread] = []

    for job_idx, job_spec in enumerate(job_specs):
        workload = job_spec.workload
        job_run_name = f"{run_name}_job{job_idx}_{workload.model_name}"

        th = JobThread(
            name=job_run_name,
            target=_run_one_pytorch_job,
            kwargs={
                "job_spec": job_spec,
                "execution": execution,
                "system": system,
                "run_name": job_run_name,
                "job_idx": job_idx,
            },
        )
        threads.append(th)

    for th in threads:
        th.start()

    for th in threads:
        th.join()

    results: dict[str, JobRunResult] = {}
    for th in threads:
        if th.error is not None:
            raise th.error
        assert th.result is not None
        results[th.result.summary_row["run_name"]] = th.result

    return MultiJobRunResult(per_job_results=results)