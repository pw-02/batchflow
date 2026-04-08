from __future__ import annotations

import logging
import multiprocessing as mp
import threading
import traceback
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
from torch import nn

from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest

from experiments.common.model_zoo import build_model
from experiments.common.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)
from experiments.conf.types import (
    BatchflowSystemConfig,
    ExecutionConfig,
)
from experiments.runners.batchflow_runner import (
    build_batchflow_dataset,
    start_batchflow_runtime,
)

LOGGER = logging.getLogger("experiments.runners.batchflow_multi_job_runner")

JobLaunchMode = Literal["thread", "process"]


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


def _validate_shared_runtime_assumptions(job_specs: tuple[Any, ...]) -> None:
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
                "batchflow_multi_job_runner expects one shared transform per run; "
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
                "batchflow_multi_job_runner expects one shared dataset source per run"
            )


def _get_job_execution(
    *,
    base_execution: ExecutionConfig,
    job_spec: Any,
) -> ExecutionConfig:
    job_device = getattr(job_spec, "device", None)
    job_use_amp = getattr(job_spec, "use_amp", None)

    return replace(
        base_execution,
        device=(job_device if job_device is not None else base_execution.device),
        use_amp=(job_use_amp if job_use_amp is not None else base_execution.use_amp),
    )


def _run_one_batchflow_job_shared_runtime(
    *,
    job_spec: Any,
    execution_config: ExecutionConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    job_idx: int,
    num_classes: int | None,
    pretrained: bool = False,
) -> JobRunResult:
    workload_config = job_spec.workload
    job_execution = _get_job_execution(
        base_execution=execution_config,
        job_spec=job_spec,
    )

    set_seed(workload_config.seed)
    device, use_amp = resolve_device_and_amp(job_execution)

    dataset = build_batchflow_dataset(
        batchflow_config=batchflow_config,
        workload_config=workload_config,
    )

    model = build_model(
        workload_config.model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=workload_config.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    step_rows, summary_row = run_training_loop(
        mode=run_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=workload_config.num_steps,
        warmup_steps=workload_config.warmup_steps,
        extra_summary={
            "system": "batchflow",
            "run_name": run_name,
            "job_name": run_name,
            "job_index": job_idx,
            "multi_job_mode": "shared_runtime",
            "multi_job_launch_mode": getattr(job_spec, "job_launch_mode", None),
            "model_name": workload_config.model_name,
            "transform_name": workload_config.transform_name,
            "batchflow_worker_count": batchflow_config.worker_count,
            "scheduler_mode": batchflow_config.scheduler_mode,
            "scheduling_trainer_feedback_weight": batchflow_config.scheduling_trainer_feedback_weight,
            "worker_launch_mode": batchflow_config.worker_launch_mode,
            "assigned_device": str(device),
            "assigned_use_amp": int(use_amp),
            "planner_addr": batchflow_config.planner_addr,
        },
        device=device,
        use_amp=use_amp,
        show_progress=False,
        progress_desc=run_name,
    )

    return JobRunResult(
        step_rows=step_rows,
        summary_row=summary_row,
    )


def _job_process_main(
    *,
    result_queue,
    job_spec: Any,
    execution_config: ExecutionConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    job_idx: int,
    num_classes: int | None,
    pretrained: bool,
) -> None:
    try:
        result = _run_one_batchflow_job_shared_runtime(
            job_spec=job_spec,
            execution_config=execution_config,
            batchflow_config=batchflow_config,
            run_name=run_name,
            job_idx=job_idx,
            num_classes=num_classes,
            pretrained=pretrained,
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


def _run_jobs_in_threads(
    *,
    job_specs: tuple[Any, ...],
    execution_config: ExecutionConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    pretrained: bool,
    num_classes: int | None,
) -> MultiJobRunResult:
    threads: list[JobThread] = []

    for job_idx, job_spec in enumerate(job_specs):
        workload = job_spec.workload
        job_run_name = f"{run_name}_job{job_idx}_{workload.model_name}"

        th = JobThread(
            name=job_run_name,
            target=_run_one_batchflow_job_shared_runtime,
            kwargs={
                "job_spec": job_spec,
                "execution_config": execution_config,
                "batchflow_config": batchflow_config,
                "run_name": job_run_name,
                "job_idx": job_idx,
                "num_classes": num_classes,
                "pretrained": pretrained,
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


def _run_jobs_in_processes(
    *,
    job_specs: tuple[Any, ...],
    execution_config: ExecutionConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    pretrained: bool,
    num_classes: int | None,
) -> MultiJobRunResult:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes: list[mp.Process] = []

    for job_idx, job_spec in enumerate(job_specs):
        workload = job_spec.workload
        job_run_name = f"{run_name}_job{job_idx}_{workload.model_name}"

        proc = ctx.Process(
            target=_job_process_main,
            kwargs={
                "result_queue": result_queue,
                "job_spec": job_spec,
                "execution_config": execution_config,
                "batchflow_config": batchflow_config,
                "run_name": job_run_name,
                "job_idx": job_idx,
                "num_classes": num_classes,
                "pretrained": pretrained,
            },
            name=job_run_name,
            daemon=False,
        )
        proc.start()
        processes.append(proc)

    results: dict[str, JobRunResult] = {}
    errors: list[str] = []

    try:
        for _ in processes:
            msg = result_queue.get()
            if msg["ok"]:
                result: JobRunResult = msg["result"]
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
            "one or more batchflow multi-job subprocesses failed:\n\n"
            + "\n\n".join(errors)
        )

    return MultiJobRunResult(per_job_results=results)


def run_batchflow_multi_job(
    *,
    job_specs: tuple[Any, ...],
    execution_config: ExecutionConfig,
    batchflow_config: BatchflowSystemConfig,
    run_name: str,
    pretrained: bool = False,
    mode: JobLaunchMode = "process",
) -> MultiJobRunResult:
    if not job_specs:
        return MultiJobRunResult(per_job_results={})

    _validate_shared_runtime_assumptions(job_specs)

    shared_workload = job_specs[0].workload

    manifest = build_s3_imagefolder_manifest(
        dataset_id=shared_workload.dataset_name,
        dataset_version=shared_workload.dataset_version,
        prefix_uri=shared_workload.dataset_uri,
        split=shared_workload.split,
        transform_name=shared_workload.transform_name,
    )

    runtime = start_batchflow_runtime(
        batchflow_config=batchflow_config,
        workload_config=shared_workload,
        manifest=manifest,
    )

    num_classes = getattr(manifest, "num_classes", None)

    try:
        if mode == "thread":
            return _run_jobs_in_threads(
                job_specs=job_specs,
                execution_config=execution_config,
                batchflow_config=batchflow_config,
                run_name=run_name,
                pretrained=pretrained,
                num_classes=num_classes,
            )

        if mode == "process":
            return _run_jobs_in_processes(
                job_specs=job_specs,
                execution_config=execution_config,
                batchflow_config=batchflow_config,
                run_name=run_name,
                pretrained=pretrained,
                num_classes=num_classes,
            )

        raise ValueError(f"unsupported mode={mode!r}")

    finally:
        runtime.stop()