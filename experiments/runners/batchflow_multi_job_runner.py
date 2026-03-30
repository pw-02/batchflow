from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn

# from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.trainer.pytorch_dataset_mp import BatchFlowIterableDataset, BatchFlowTorchConfig

from experiments.common.model_zoo import build_model
from experiments.common.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)
from experiments.runners.batchflow_runner import launch_batchflow_runtime

LOGGER = logging.getLogger("experiments.runners.batchflow_multi_job_runner")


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


def _validate_shared_batchflow_runtime_assumptions(job_specs: tuple[Any, ...]) -> None:
    if not job_specs:
        return

    first = job_specs[0].workload
    shared_transform = first.transform_name
    shared_dataset_name = first.dataset_name
    shared_dataset_version = first.dataset_version
    shared_dataset_uri = first.dataset_uri
    shared_split = first.split
    shared_region = first.region_name

    for idx, js in enumerate(job_specs[1:], start=1):
        w = js.workload
        if w.transform_name != shared_transform:
            raise ValueError(
                f"current batchflow_multi_job_runner expects one shared transform per run; "
                f"job 0 transform={shared_transform}, job {idx} transform={w.transform_name}"
            )
        if (
            w.dataset_name != shared_dataset_name
            or w.dataset_version != shared_dataset_version
            or w.dataset_uri != shared_dataset_uri
            or w.split != shared_split
            or w.region_name != shared_region
        ):
            raise ValueError(
                "current batchflow_multi_job_runner expects one shared dataset source per run"
            )


def _run_one_batchflow_job(
    *,
    job_spec,
    execution,
    system,
    run_name: str,
    job_idx: int,
    num_classes: int,
    planner_addr: str,
) -> JobRunResult:
    workload = job_spec.workload

    job_execution = replace(
        execution,
        device=(job_spec.device if job_spec.device is not None else execution.device),
        use_amp=(job_spec.use_amp if job_spec.use_amp is not None else execution.use_amp),
    )

    set_seed(workload.seed)
    device, use_amp = resolve_device_and_amp(job_execution)

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=planner_addr,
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
            planner_timeout_seconds=5.0,
            prefetch_batches=system.batchflow_prefetch_batches,
            queue_get_timeout_seconds=0.5,
        )
    )

    model = build_model(
        workload.model_name,
        num_classes=num_classes,
        pretrained=False,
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
            "job_name": run_name,
            "job_index": job_idx,
            "model_name": workload.model_name,
            "transform_name": workload.transform_name,
            "batchflow_worker_count": system.batchflow_worker_count,
            "scheduler_mode": system.scheduler_mode,
            "trainer_feedback_weight": system.trainer_feedback_weight,
            "worker_launch_mode": system.worker_launch_mode,
            "assigned_device": str(device),
            "assigned_use_amp": int(use_amp),
        },
        device=device,
        use_amp=use_amp,
        show_progress=False,
    )

    return JobRunResult(step_rows=step_rows, summary_row=summary)


def run_batchflow_multi_job(
    *,
    job_specs: tuple[Any, ...],
    execution: Any,
    system: Any,
    run_name: str,
) -> MultiJobRunResult:
    _validate_shared_batchflow_runtime_assumptions(job_specs)

    shared_workload = job_specs[0].workload

    runtime, num_classes = launch_batchflow_runtime(
        workload=shared_workload,
        execution=execution,
        system=system,
    )

    try:
        threads: list[JobThread] = []

        for job_idx, job_spec in enumerate(job_specs):
            workload = job_spec.workload
            job_run_name = f"{run_name}_job{job_idx}_{workload.model_name}"

            th = JobThread(
                name=job_run_name,
                target=_run_one_batchflow_job,
                kwargs={
                    "job_spec": job_spec,
                    "execution": execution,
                    "system": system,
                    "run_name": job_run_name,
                    "job_idx": job_idx,
                    "num_classes": num_classes,
                    "planner_addr": system.planner_addr,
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

    finally:
        runtime.shutdown()