from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from experiments.common.model_zoo import build_model
from experiments.config.types import JobConfig, PytorchSystemConfig
from experiments.common.reporting import (
    CsvStepWriter,
    build_summary_from_steps_csv,
)
from experiments.runners.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)

LOGGER = logging.getLogger("experiments.runners.pytorch_runner")


@dataclass(frozen=True)
class PytorchJobResult:
    steps_path: Path
    summary_row: dict[str, Any]


@dataclass(frozen=True)
class PytorchRunResult:
    per_job_results: dict[str, PytorchJobResult]


def build_pytorch_dataloader(
    *,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
    pin_memory: bool,
) -> DataLoader:
    dataset = S3ImageFolderDataset(
        dataset_id=job_config.dataset_name,
        dataset_version=job_config.dataset_version,
        prefix_uri=job_config.dataset_uri,
        split=job_config.split,
        transform_name=job_config.transform_name,
        simulated_processing_delay_ms=job_config.simulated_processing_delay_ms,
    )

    persistent_workers = (
        pytorch_config.persistent_workers
        and pytorch_config.num_workers > 0
    )

    return DataLoader(
        dataset,
        batch_size=job_config.batch_size,
        shuffle=job_config.shuffle,
        drop_last=job_config.drop_last,
        num_workers=pytorch_config.num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
    )


def _make_extra_summary(
    *,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    job_index: int,
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    return {
        "system": "pytorch",
        "run_name": run_name,
        "job_name": job_config.name,
        "job_index": job_index,
        "model_name": job_config.model_name,
        "transform_name": job_config.transform_name,
        "dataset_name": job_config.dataset_name,
        "dataset_version": job_config.dataset_version,
        "dataset_uri": job_config.dataset_uri,
        "split": job_config.split,
        "pytorch_num_workers": pytorch_config.num_workers,
        "pytorch_persistent_workers": pytorch_config.persistent_workers,
        "assigned_device": str(device),
        "assigned_use_amp": use_amp,
    }


def _run_pytorch_job(
    *,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    job_index: int,
    steps_path: Path,
    base_meta: dict[str, Any],
    num_jobs: int,
    pretrained: bool = False,
    show_progress: bool = False,
    flush_every_steps: int = 10,
) -> PytorchJobResult:
    set_seed(job_config.seed)

    device, use_amp = resolve_device_and_amp(
        job_config.device,
        job_config.use_amp,
    )

    dataloader = build_pytorch_dataloader(
        job_config=job_config,
        pytorch_config=pytorch_config,
        pin_memory=device.type == "cuda",
    )

    dataset = dataloader.dataset
    num_classes = (
        len(dataset.class_to_idx)
        if hasattr(dataset, "class_to_idx")
        else None
    )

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

    step_writer = CsvStepWriter(
        path=steps_path,
        base_meta=base_meta,
        job_name=run_name,
        flush_every_steps=flush_every_steps,
    )

    extra_summary = _make_extra_summary(
        job_config=job_config,
        pytorch_config=pytorch_config,
        run_name=run_name,
        job_index=job_index,
        device=device,
        use_amp=use_amp,
    )

    try:
        runtime_summary = run_training_loop(
            mode="pytorch",
            batch_iter=dataloader,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            num_steps=job_config.num_steps,
            warmup_steps=job_config.warmup_steps,
            simulated_compute_time_s=job_config.simulated_compute_time_s,
            device=device,
            use_amp=use_amp,
            show_progress=show_progress,
            progress_desc=run_name,
            on_step_end=step_writer.write_step,
        )
    finally:
        step_writer.close()

    summary_row = build_summary_from_steps_csv(
        path=steps_path,
        mode="pytorch",
        warmup_steps=job_config.warmup_steps,
        extra_summary={
            **runtime_summary,
            **extra_summary,
            **base_meta,
            "job_name": run_name,
            "num_jobs": num_jobs,
        },
    )

    return PytorchJobResult(
        steps_path=steps_path,
        summary_row=summary_row,
    )


def _job_process_main(
    *,
    result_queue: mp.Queue,
    job_config: JobConfig,
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    job_index: int,
    steps_path: Path,
    base_meta: dict[str, Any],
    num_jobs: int,
    pretrained: bool,
    flush_every_steps: int,
) -> None:
    try:
        result = _run_pytorch_job(
            job_config=job_config,
            pytorch_config=pytorch_config,
            run_name=run_name,
            job_index=job_index,
            steps_path=steps_path,
            base_meta=base_meta,
            num_jobs=num_jobs,
            pretrained=pretrained,
            show_progress=False,
            flush_every_steps=flush_every_steps,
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
) -> dict[str, PytorchJobResult]:
    results: dict[str, PytorchJobResult] = {}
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
            result: PytorchJobResult = msg["result"]
            results[str(msg["run_name"])] = result
        else:
            errors.append(str(msg["error"]))

    for proc in processes:
        proc.join(timeout=10.0)

    for proc in processes:
        if proc.is_alive():
            LOGGER.warning("terminating hung pytorch job process name=%s", proc.name)
            proc.terminate()
            proc.join(timeout=5.0)

        if proc.is_alive():
            LOGGER.warning("killing hung pytorch job process name=%s", proc.name)
            proc.kill()
            proc.join(timeout=5.0)

    if errors:
        raise RuntimeError(
            "one or more pytorch job subprocesses failed:\n\n"
            + "\n\n".join(errors)
        )

    return results


def _steps_path(
    *,
    workload_dir: Path,
    run_name: str,
    job_name: str,
    num_jobs: int,
) -> Path:
    if num_jobs == 1:
        return workload_dir / "steps.csv"

    safe = "".join(
        ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
        for ch in job_name
    ).strip("_") or "job"

    return workload_dir / f"steps_{safe}.csv"


def run_pytorch_jobs(
    *,
    job_configs: tuple[JobConfig, ...],
    pytorch_config: PytorchSystemConfig,
    run_name: str,
    workload_dir: Path,
    base_meta: dict[str, Any],
    pretrained: bool = False,
    flush_every_steps: int = 10,
) -> PytorchRunResult:
    if not job_configs:
        return PytorchRunResult(per_job_results={})

    workload_dir.mkdir(parents=True, exist_ok=True)
    num_jobs = len(job_configs)

    if num_jobs == 1:
        job_config = job_configs[0]
        job_run_name = run_name or job_config.name
        steps_path = _steps_path(
            workload_dir=workload_dir,
            run_name=run_name,
            job_name=job_run_name,
            num_jobs=num_jobs,
        )

        result = _run_pytorch_job(
            job_config=job_config,
            pytorch_config=pytorch_config,
            run_name=job_run_name,
            job_index=0,
            steps_path=steps_path,
            base_meta=base_meta,
            num_jobs=num_jobs,
            pretrained=pretrained,
            show_progress=True,
            flush_every_steps=flush_every_steps,
        )

        return PytorchRunResult(
            per_job_results={job_run_name: result}
        )

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes: list[mp.Process] = []

    for job_index, job_config in enumerate(job_configs):
        job_run_name = f"{run_name}_job{job_index}_{job_config.name}"
        steps_path = _steps_path(
            workload_dir=workload_dir,
            run_name=run_name,
            job_name=job_run_name,
            num_jobs=num_jobs,
        )

        proc = ctx.Process(
            target=_job_process_main,
            kwargs={
                "result_queue": result_queue,
                "job_config": job_config,
                "pytorch_config": pytorch_config,
                "run_name": job_run_name,
                "job_index": job_index,
                "steps_path": steps_path,
                "base_meta": base_meta,
                "num_jobs": num_jobs,
                "pretrained": pretrained,
                "flush_every_steps": flush_every_steps,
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

    return PytorchRunResult(
        per_job_results=results,
    )