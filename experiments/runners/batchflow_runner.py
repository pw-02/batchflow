from __future__ import annotations

import logging
import multiprocessing as mp
import queue
import traceback
from pathlib import Path

import torch
from torch import nn

from batchflow.integrations.pytorch.iterable_dataset import BatchFlowIterableDataset
from experiments.common.model_zoo import build_model
from experiments.common.reporting import (
    PerStepMetricsWriter,
    per_step_metrics_path_for_job,
)
from experiments.config.types import BatchFlowTorchClientConfig, JobConfig
from experiments.runners.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)


LOGGER = logging.getLogger("experiments.runners.batchflow_runner")


def _infer_num_classes(job_config: JobConfig) -> int:
    dataset_id = job_config.batchflow.dataset_id.lower()

    if "cifar10" in dataset_id:
        return 10

    if "imagenet" in dataset_id:
        return 1000

    return 1000


def build_batchflow_dataset(
    *,
    job_config: JobConfig,
    client_config: BatchFlowTorchClientConfig,
) -> BatchFlowIterableDataset:
    return BatchFlowIterableDataset(
        coordinator_address=client_config.coordinator_address,
        dataset_id=job_config.batchflow.dataset_id,
        job_id=job_config.name,
        max_batches=job_config.warmup_steps + job_config.num_steps,
        lookahead_batches=client_config.lookahead_batches,
        request_poll_interval_seconds=(
            client_config.request_poll_interval_seconds
        ),
        fetch_timeout_seconds=client_config.fetch_timeout_seconds,
        coordinator_timeout_seconds=client_config.coordinator_timeout_seconds,
        max_ready_batches=client_config.max_ready_batches,
        parallel_fetch_workers=client_config.parallel_fetch_workers,
        ready_queue_timeout_seconds=client_config.ready_queue_timeout_seconds,
        pin_memory=client_config.pin_memory,
        finish_job_on_close=client_config.finish_job_on_close,
        log_interval_seconds=client_config.log_interval_seconds,
        log_every_n_batches=client_config.log_every_n_batches,
        log_trainer_waits=client_config.log_trainer_waits,
        log_pending_batch_every_n_polls=(
            client_config.log_pending_batch_every_n_polls
        ),
    )


def _run_batchflow_job(
    *,
    job_config: JobConfig,
    client_config: BatchFlowTorchClientConfig,
    per_step_metrics_path: Path,
    pretrained: bool = False,
    show_progress: bool = False,
    flush_every_steps: int = 10,
) -> None:
    set_seed(job_config.seed)

    device, use_amp = resolve_device_and_amp(
        job_config.device,
        job_config.use_amp,
    )

    dataset = build_batchflow_dataset(
        job_config=job_config,
        client_config=client_config,
    )

    model = build_model(
        job_config.model_name,
        num_classes=_infer_num_classes(job_config),
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=job_config.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    metrics_writer = PerStepMetricsWriter(
        path=per_step_metrics_path,
        flush_every_steps=flush_every_steps,
    )

    try:
        run_training_loop(
            mode="batchflow",
            batch_iter=dataset,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            num_steps=job_config.num_steps,
            warmup_steps=job_config.warmup_steps,
            simulated_compute_time_s=job_config.simulated_compute_time_s,
            device=device,
            use_amp=use_amp,
            show_progress=show_progress,
            progress_desc=job_config.name,
            on_step_end=metrics_writer.write_step,
        )
    finally:
        metrics_writer.close()


def _job_process_main(
    *,
    result_queue: mp.Queue,
    job_config: JobConfig,
    client_config: BatchFlowTorchClientConfig,
    per_step_metrics_path: Path,
    pretrained: bool,
    flush_every_steps: int,
) -> None:
    try:
        _run_batchflow_job(
            job_config=job_config,
            client_config=client_config,
            per_step_metrics_path=per_step_metrics_path,
            pretrained=pretrained,
            show_progress=False,
            flush_every_steps=flush_every_steps,
        )

        result_queue.put(
            {
                "ok": True,
                "job_name": job_config.name,
            }
        )

    except BaseException:
        result_queue.put(
            {
                "ok": False,
                "job_name": job_config.name,
                "error": traceback.format_exc(),
            }
        )


def _collect_process_results(
    *,
    processes: list[mp.Process],
    result_queue: mp.Queue,
) -> None:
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

        if not msg["ok"]:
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


def run_batchflow_jobs(
    *,
    job_configs: tuple[JobConfig, ...],
    batchflow_client_config: BatchFlowTorchClientConfig,
    output_dir: Path,
    pretrained: bool = False,
    flush_every_steps: int = 10,
) -> None:
    if not job_configs:
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    if len(job_configs) == 1:
        job_config = job_configs[0]

        _run_batchflow_job(
            job_config=job_config,
            client_config=batchflow_client_config,
            per_step_metrics_path=per_step_metrics_path_for_job(
                workload_dir=output_dir,
                job_name=job_config.name,
            ),
            pretrained=pretrained,
            show_progress=True,
            flush_every_steps=flush_every_steps,
        )
        return

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes: list[mp.Process] = []

    for job_config in job_configs:
        per_step_metrics_path = per_step_metrics_path_for_job(
            workload_dir=output_dir,
            job_name=job_config.name,
        )

        proc = ctx.Process(
            target=_job_process_main,
            kwargs={
                "result_queue": result_queue,
                "job_config": job_config,
                "client_config": batchflow_client_config,
                "per_step_metrics_path": per_step_metrics_path,
                "pretrained": pretrained,
                "flush_every_steps": flush_every_steps,
            },
            name=job_config.name,
            daemon=False,
        )

        proc.start()
        processes.append(proc)

    _collect_process_results(
        processes=processes,
        result_queue=result_queue,
    )