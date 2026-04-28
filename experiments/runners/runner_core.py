from __future__ import annotations

import logging
import time
from typing import Any, Iterable

import torch
from torch import nn
from tqdm import tqdm

from batchflow.common.utils import ResourceMonitor, SmoothedMeter
from experiments.common.metrics import (
    avg,
    build_data_bottleneck_metrics,
    throughput_from_rows,
)
from experiments.common.model_zoo import prepare_model_images

LOGGER = logging.getLogger("batchflow.experiments.runner_core")


def resolve_device_and_amp(
    execution_or_device: Any = "auto",
    use_amp: bool | None = None,
) -> tuple[torch.device, bool]:
    if hasattr(execution_or_device, "device") and hasattr(
        execution_or_device,
        "use_amp",
    ):
        device_str = execution_or_device.device
        use_amp_value = execution_or_device.use_amp
    else:
        device_str = execution_or_device
        use_amp_value = use_amp

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(device_str))

    if use_amp_value is None:
        amp_enabled = device.type == "cuda"
    else:
        amp_enabled = bool(use_amp_value) and device.type == "cuda"

    return device, amp_enabled


def set_seed(seed: int | None) -> None:
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _maybe_cuda_sync(device: torch.device | None) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize()


def _batch_scalar(
    batch: dict[str, Any],
    key: str,
    *,
    default: float = 0.0,
    reduce_tensor: bool = True,
) -> float:
    value = batch.get(key)
    if value is None:
        return default

    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return default
        if reduce_tensor:
            return float(value.sum().item())
        return float(value.item())

    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _extract_batch_metrics(batch: dict[str, Any]) -> dict[str, float]:
    return {
        # Baseline PyTorch dataloader timing
        "baseline_io_time_sec": _batch_scalar(batch, "io_time_sec"),
        "baseline_decode_time_sec": _batch_scalar(batch, "decode_time_sec"),
        "baseline_transform_time_sec": _batch_scalar(batch, "transform_time_sec"),

        # BatchFlow worker-side timing
        "batchflow_worker_io_time_sec": _batch_scalar(batch, "worker_io_time_sec"),
        "batchflow_worker_decode_time_sec": _batch_scalar(batch, "worker_decode_time_sec"),
        "batchflow_worker_transform_time_sec": _batch_scalar(batch, "worker_transform_time_sec"),
        "batchflow_worker_stack_time_sec": _batch_scalar(batch, "worker_stack_time_sec"),
        "batchflow_worker_serialize_time_sec": _batch_scalar(batch, "worker_serialize_time_sec"),

        # BatchFlow trainer/coordinator timing
        "batchflow_fetch_time_sec": _batch_scalar(batch, "fetch_time_sec"),
        "batchflow_coordinator_rpc_time_sec": _batch_scalar(batch, "coordinator_rpc_time_sec"),
        "batchflow_coordinator_sleep_time_sec": _batch_scalar(batch, "coordinator_sleep_time_sec"),
        "batchflow_coordinator_wait_total_time_sec": _batch_scalar(batch, "coordinator_wait_total_time_sec"),
        "batchflow_coordinator_pending_polls": _batch_scalar(batch, "coordinator_pending_polls"),

        # Trainer-side queue/decode timing
        "trainer_decode_time_sec": _batch_scalar(batch, "trainer_decode_time_sec"),
        "trainer_pin_time_sec": _batch_scalar(batch, "trainer_pin_time_sec"),
        "prefetch_queue_size_before_put": _batch_scalar(batch, "prefetch_queue_size_before_put"),
        "trainer_queue_size_after_get": _batch_scalar(batch, "trainer_queue_size_after_get"),
        "trainer_queue_empty_events": _batch_scalar(batch, "trainer_queue_empty_events"),
    }


def _compute_bottleneck_percent(
    *,
    data_time_sec: float,
    compute_time_sec: float,
) -> float:
    return data_time_sec / max(data_time_sec + compute_time_sec, 1e-12)


def _update_runtime_feedback(
    *,
    batch_iter_obj: Any,
    data_time_meter: SmoothedMeter,
    compute_time_meter: SmoothedMeter,
    batch_metrics: dict[str, float],
) -> None:
    update_feedback_fn = getattr(batch_iter_obj, "update_runtime_feedback", None)
    if not callable(update_feedback_fn):
        return

    avg_data_bottleneck_percent = _compute_bottleneck_percent(
        data_time_sec=data_time_meter.avg,
        compute_time_sec=compute_time_meter.avg,
    )

    try:
        update_feedback_fn(
            data_bottleneck_percent=avg_data_bottleneck_percent,
            avg_data_time_sec=data_time_meter.avg,
            avg_compute_time_sec=compute_time_meter.avg,
            avg_coordinator_wait_total_time_sec=batch_metrics[
                "batchflow_coordinator_wait_total_time_sec"
            ],
            avg_coordinator_pending_polls=batch_metrics[
                "batchflow_coordinator_pending_polls"
            ],
        )
    except Exception:
        LOGGER.exception("failed to update batch iterator runtime feedback")


def _make_step_row(
    *,
    mode: str,
    step: int,
    warmup_steps: int,
    batch: dict[str, Any],
    batch_size: int,
    loss_value: float,
    data_time_sec: float,
    compute_time_sec: float,
    h2d_time_sec: float,
    forward_time_sec: float,
    backward_time_sec: float,
    optimizer_step_time_sec: float,
    step_time_sec: float,
    samples_per_sec: float,
    throughput_meter: SmoothedMeter,
    data_time_meter: SmoothedMeter,
    compute_time_meter: SmoothedMeter,
    step_time_meter: SmoothedMeter,
    batch_metrics: dict[str, float],
    elapsed_time_sec: float,
    simulated_compute_time_s: float,
    device: torch.device | None,
    amp_enabled: bool,
) -> dict[str, Any]:
    current_data_bottleneck_percent = _compute_bottleneck_percent(
        data_time_sec=data_time_sec,
        compute_time_sec=compute_time_sec,
    )
    avg_data_bottleneck_percent = _compute_bottleneck_percent(
        data_time_sec=data_time_meter.avg,
        compute_time_sec=compute_time_meter.avg,
    )

    return {
        "mode": mode,
        "step": step,
        "warmup": int(step < warmup_steps),
        "batch_size": batch_size,
        "loss": loss_value,
        "data_time_sec": data_time_sec,
        "compute_time_sec": compute_time_sec,
        "h2d_time_sec": h2d_time_sec,
        "forward_time_sec": forward_time_sec,
        "backward_time_sec": backward_time_sec,
        "optimizer_step_time_sec": optimizer_step_time_sec,
        "step_time_sec": step_time_sec,
        "samples_per_sec": samples_per_sec,
        "rolling_samples_per_sec": throughput_meter.avg,
        "avg_data_time_sec": data_time_meter.avg,
        "avg_compute_time_sec": compute_time_meter.avg,
        "avg_step_time_sec": step_time_meter.avg,
        "data_bottleneck_percent": current_data_bottleneck_percent,
        "avg_data_bottleneck_percent": avg_data_bottleneck_percent,
        "batch_index": int(batch.get("batch_index", -1)),
        "batch_id": str(batch.get("batch_id", "")),
        "job_id": str(batch.get("job_id", "")),
        **batch_metrics,
        "elapsed_time_sec": elapsed_time_sec,
        "simulated_compute_time_s": simulated_compute_time_s,
        "device": str(device) if device is not None else "cpu",
        "use_amp": int(amp_enabled),
    }


def _build_summary(
    *,
    mode: str,
    rows: list[dict[str, Any]],
    warmup_steps: int,
    device: torch.device | None,
    amp_enabled: bool,
    resource_summary: dict[str, Any],
    extra_summary: dict[str, Any] | None,
) -> dict[str, Any]:
    valid_rows = rows[warmup_steps:] if len(rows) > warmup_steps else rows

    total_time_sec, batches_per_sec, samples_per_sec = throughput_from_rows(valid_rows)

    avg_data_time_sec = avg(valid_rows, "data_time_sec")
    avg_compute_time_sec = avg(valid_rows, "compute_time_sec")

    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "total_time_sec": total_time_sec,
        **build_data_bottleneck_metrics(
            avg_data_time_sec=avg_data_time_sec,
            avg_compute_time_sec=avg_compute_time_sec,
        ),
        "batches_per_sec": batches_per_sec,
        "samples_per_sec": samples_per_sec,
        "avg_data_time_sec": avg_data_time_sec,
        "avg_compute_time_sec": avg_compute_time_sec,
        "avg_h2d_time_sec": avg(valid_rows, "h2d_time_sec"),
        "avg_forward_time_sec": avg(valid_rows, "forward_time_sec"),
        "avg_backward_time_sec": avg(valid_rows, "backward_time_sec"),
        "avg_optimizer_step_time_sec": avg(valid_rows, "optimizer_step_time_sec"),
        "avg_step_time_sec": avg(valid_rows, "step_time_sec"),
        "avg_baseline_io_time_sec": avg(valid_rows, "baseline_io_time_sec"),
        "avg_baseline_decode_time_sec": avg(valid_rows, "baseline_decode_time_sec"),
        "avg_baseline_transform_time_sec": avg(valid_rows, "baseline_transform_time_sec"),
        "avg_batchflow_worker_io_time_sec": avg(valid_rows, "batchflow_worker_io_time_sec"),
        "avg_batchflow_worker_decode_time_sec": avg(valid_rows, "batchflow_worker_decode_time_sec"),
        "avg_batchflow_worker_transform_time_sec": avg(valid_rows, "batchflow_worker_transform_time_sec"),
        "avg_batchflow_worker_stack_time_sec": avg(valid_rows, "batchflow_worker_stack_time_sec"),
        "avg_batchflow_worker_serialize_time_sec": avg(valid_rows, "batchflow_worker_serialize_time_sec"),
        "avg_batchflow_fetch_time_sec": avg(valid_rows, "batchflow_fetch_time_sec"),
        "avg_batchflow_coordinator_rpc_time_sec": avg(valid_rows, "batchflow_coordinator_rpc_time_sec"),
        "avg_batchflow_coordinator_sleep_time_sec": avg(valid_rows, "batchflow_coordinator_sleep_time_sec"),
        "avg_batchflow_coordinator_wait_total_time_sec": avg(valid_rows, "batchflow_coordinator_wait_total_time_sec"),
        "avg_batchflow_coordinator_pending_polls": avg(valid_rows, "batchflow_coordinator_pending_polls"),
        "avg_trainer_decode_time_sec": avg(valid_rows, "trainer_decode_time_sec"),
        "avg_trainer_pin_time_sec": avg(valid_rows, "trainer_pin_time_sec"),
        "avg_prefetch_queue_size_before_put": avg(valid_rows, "prefetch_queue_size_before_put"),
        "avg_trainer_queue_size_after_get": avg(valid_rows, "trainer_queue_size_after_get"),
        "avg_trainer_queue_empty_events": avg(valid_rows, "trainer_queue_empty_events"),
        "device": str(device) if device is not None else "cpu",
        "use_amp": int(amp_enabled),
        **resource_summary,
    }

    if extra_summary:
        summary.update(extra_summary)

    return summary


def run_training_loop(
    *,
    mode: str,
    batch_iter: Iterable[dict[str, Any]],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    num_steps: int,
    warmup_steps: int,
    simulated_compute_time_s: float = 0.0,
    extra_summary: dict[str, Any] | None = None,
    device: torch.device | None = None,
    use_amp: bool = False,
    show_progress: bool = True,
    progress_desc: str | None = None,
    progress_leave: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    amp_enabled = bool(use_amp and device is not None and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    rows: list[dict[str, Any]] = []
    batch_iter_obj = iter(batch_iter)
    start_time = time.perf_counter()

    progress = tqdm(
        total=num_steps,
        desc=(progress_desc or mode),
        leave=progress_leave,
        disable=not show_progress,
    )

    resource_monitor = ResourceMonitor(
        sample_interval_seconds=0.25,
        logger=LOGGER,
    )
    resource_monitor.start()
    resource_summary: dict[str, Any] = {}

    try:
        model.train()

        for step in range(num_steps):
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            try:
                batch = next(batch_iter_obj)
            except StopIteration:
                break
            data_time_sec = time.perf_counter() - data_start

            batch_metrics = _extract_batch_metrics(batch)

            images = prepare_model_images(batch["image"])
            labels = batch["label"].long()

            h2d_start = time.perf_counter()
            if device is not None:
                non_blocking = device.type == "cuda"
                images = images.to(device, non_blocking=non_blocking)
                labels = labels.to(device, non_blocking=non_blocking)
                _maybe_cuda_sync(device)
            h2d_time_sec = time.perf_counter() - h2d_start

            compute_start = time.perf_counter()

            forward_time_sec = 0.0
            backward_time_sec = 0.0
            optimizer_step_time_sec = 0.0

            if simulated_compute_time_s > 0:
                time.sleep(simulated_compute_time_s)
                loss_value = 0.0
                compute_time_sec = time.perf_counter() - compute_start
            else:
                optimizer.zero_grad(set_to_none=True)

                forward_start = time.perf_counter()
                with torch.amp.autocast(
                    device_type=(device.type if device is not None else "cpu"),
                    enabled=amp_enabled,
                ):
                    logits = model(images)
                    loss = criterion(logits, labels)

                _maybe_cuda_sync(device)
                forward_time_sec = time.perf_counter() - forward_start

                backward_start = time.perf_counter()
                if amp_enabled:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                _maybe_cuda_sync(device)
                backward_time_sec = time.perf_counter() - backward_start

                optimizer_start = time.perf_counter()
                if amp_enabled:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                _maybe_cuda_sync(device)
                optimizer_step_time_sec = time.perf_counter() - optimizer_start

                loss_value = float(loss.item())
                compute_time_sec = time.perf_counter() - compute_start

            step_time_sec = time.perf_counter() - step_start
            batch_size = int(images.shape[0])
            samples_per_sec = batch_size / max(step_time_sec, 1e-12)

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            _update_runtime_feedback(
                batch_iter_obj=batch_iter_obj,
                data_time_meter=data_time_meter,
                compute_time_meter=compute_time_meter,
                batch_metrics=batch_metrics,
            )

            row = _make_step_row(
                mode=mode,
                step=step,
                warmup_steps=warmup_steps,
                batch=batch,
                batch_size=batch_size,
                loss_value=loss_value,
                data_time_sec=data_time_sec,
                compute_time_sec=compute_time_sec,
                h2d_time_sec=h2d_time_sec,
                forward_time_sec=forward_time_sec,
                backward_time_sec=backward_time_sec,
                optimizer_step_time_sec=optimizer_step_time_sec,
                step_time_sec=step_time_sec,
                samples_per_sec=samples_per_sec,
                throughput_meter=throughput_meter,
                data_time_meter=data_time_meter,
                compute_time_meter=compute_time_meter,
                step_time_meter=step_time_meter,
                batch_metrics=batch_metrics,
                elapsed_time_sec=time.perf_counter() - start_time,
                simulated_compute_time_s=simulated_compute_time_s,
                device=device,
                amp_enabled=amp_enabled,
            )
            rows.append(row)

            progress.update(1)
            progress.set_postfix(
                step=step,
                warmup=row["warmup"],
                data_ms=f"{data_time_sec * 1000.0:.1f}",
                compute_ms=f"{compute_time_sec * 1000.0:.1f}",
                h2d_ms=f"{h2d_time_sec * 1000.0:.1f}",
                fwd_ms=f"{forward_time_sec * 1000.0:.1f}",
                bwd_ms=f"{backward_time_sec * 1000.0:.1f}",
                opt_ms=f"{optimizer_step_time_sec * 1000.0:.1f}",
                step_ms=f"{step_time_sec * 1000.0:.1f}",
                sps=f"{samples_per_sec:.1f}",
            )

    finally:
        progress.close()

        close_fn = getattr(batch_iter_obj, "close", None)
        if callable(close_fn):
            close_fn()

        resource_summary = resource_monitor.stop()

    summary = _build_summary(
        mode=mode,
        rows=rows,
        warmup_steps=warmup_steps,
        device=device,
        amp_enabled=amp_enabled,
        resource_summary=resource_summary,
        extra_summary=extra_summary,
    )

    return rows, summary