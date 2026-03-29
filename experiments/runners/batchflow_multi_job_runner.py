from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig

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


def _run_one_batchflow_job(
    *,
    workload,
    execution,
    system,
    run_name: str,
    job_idx: int,
    num_classes: int,
    planner_addr: str,
) -> JobRunResult:
    set_seed(workload.seed)

    device, use_amp = resolve_device_and_amp(execution)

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
        },
        device=device,
        use_amp=use_amp,
        show_progress=False,
    )

    return JobRunResult(step_rows=step_rows, summary_row=summary)


def run_batchflow_multi_job(
    *,
    workloads: tuple[Any, ...],
    execution: Any,
    system: Any,
    run_name: str,
) -> MultiJobRunResult:
    # Launch one shared BatchFlow runtime for all jobs.
    # Use the first workload to build the manifest; assumes shared dataset family.
    runtime, num_classes = launch_batchflow_runtime(
        workload=workloads[0],
        execution=execution,
        system=system,
    )

    try:
        threads: list[JobThread] = []

        for job_idx, workload in enumerate(workloads):
            job_run_name = f"{run_name}_job{job_idx}_{workload.model_name}"
            th = JobThread(
                name=job_run_name,
                target=_run_one_batchflow_job,
                kwargs={
                    "workload": workload,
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