from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import nn
from tqdm import tqdm

from batchflow.common.utils import ResourceMonitor, SmoothedMeter
from experiments.common.model_zoo import prepare_model_images


LOGGER = logging.getLogger("experiments.runners.runner_core")


def resolve_device_and_amp(
    device: str = "auto",
    use_amp: bool | None = None,
) -> tuple[torch.device, bool]:
    if device == "auto":
        resolved_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        resolved_device = torch.device(str(device))

    if use_amp is None:
        amp_enabled = resolved_device.type == "cuda"
    else:
        amp_enabled = bool(use_amp) and resolved_device.type == "cuda"

    return resolved_device, amp_enabled


def set_seed(seed: int | None) -> None:
    if seed is None:
        return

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


def _extract_baseline_metrics(batch: dict[str, Any]) -> dict[str, float]:
    return {
        "baseline_io_time_sec": _batch_scalar(batch, "io_time_sec"),
        "baseline_decode_time_sec": _batch_scalar(batch, "decode_time_sec"),
        "baseline_transform_time_sec": _batch_scalar(batch, "transform_time_sec"),
    }


def _extract_batchflow_worker_metrics(batch: dict[str, Any]) -> dict[str, float]:
    return {
        "batchflow_worker_io_time_sec": _batch_scalar(
            batch,
            "worker_io_time_sec",
        ),
        "batchflow_worker_decode_time_sec": _batch_scalar(
            batch,
            "worker_decode_time_sec",
        ),
        "batchflow_worker_transform_time_sec": _batch_scalar(
            batch,
            "worker_transform_time_sec",
        ),
        "batchflow_worker_stack_time_sec": _batch_scalar(
            batch,
            "worker_stack_time_sec",
        ),
        "batchflow_worker_serialize_time_sec": _batch_scalar(
            batch,
            "worker_serialize_time_sec",
        ),
    }


def _extract_batchflow_client_metrics(batch: dict[str, Any]) -> dict[str, float]:
    return {
        "batchflow_fetch_time_sec": _batch_scalar(
            batch,
            "fetch_time_sec",
        ),
        "batchflow_coordinator_rpc_time_sec": _batch_scalar(
            batch,
            "coordinator_rpc_time_sec",
        ),
        "batchflow_coordinator_sleep_time_sec": _batch_scalar(
            batch,
            "coordinator_sleep_time_sec",
        ),
        "batchflow_coordinator_wait_total_time_sec": _batch_scalar(
            batch,
            "coordinator_wait_total_time_sec",
        ),
        "batchflow_coordinator_pending_polls": _batch_scalar(
            batch,
            "coordinator_pending_polls",
        ),
        "trainer_decode_time_sec": _batch_scalar(
            batch,
            "trainer_decode_time_sec",
        ),
        "trainer_pin_time_sec": _batch_scalar(
            batch,
            "trainer_pin_time_sec",
        ),
        "prefetch_queue_size_before_put": _batch_scalar(
            batch,
            "prefetch_queue_size_before_put",
        ),
        "trainer_queue_size_after_get": _batch_scalar(
            batch,
            "trainer_queue_size_after_get",
        ),
        "trainer_queue_empty_events": _batch_scalar(
            batch,
            "trainer_queue_empty_events",
        ),
    }


def _extract_batch_metrics(batch: dict[str, Any]) -> dict[str, float]:
    return {
        **_extract_baseline_metrics(batch),
        **_extract_batchflow_worker_metrics(batch),
        **_extract_batchflow_client_metrics(batch),
    }


def _compute_data_bottleneck_percent(
    *,
    data_time_sec: float,
    compute_time_sec: float,
) -> float:
    return 100.0 * data_time_sec / max(data_time_sec + compute_time_sec, 1e-12)


def _update_batchflow_runtime_feedback(
    *,
    batch_iter_obj: Any,
    data_time_meter: SmoothedMeter,
    compute_time_meter: SmoothedMeter,
    batch_metrics: dict[str, float],
) -> None:
    update_feedback_fn = getattr(batch_iter_obj, "update_runtime_feedback", None)

    if not callable(update_feedback_fn):
        return

    avg_data_bottleneck_percent = _compute_data_bottleneck_percent(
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
        LOGGER.exception("failed to update BatchFlow runtime feedback")


def _make_per_step_metrics_row(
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
    data_bottleneck_percent = _compute_data_bottleneck_percent(
        data_time_sec=data_time_sec,
        compute_time_sec=compute_time_sec,
    )
    avg_data_bottleneck_percent = _compute_data_bottleneck_percent(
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
        "data_bottleneck_percent": data_bottleneck_percent,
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


def _prepare_batch_for_training(
    batch: dict[str, Any],
    *,
    device: torch.device | None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    images = prepare_model_images(batch["image"])
    labels = batch["label"].long()

    h2d_start = time.perf_counter()

    if device is not None:
        non_blocking = device.type == "cuda"
        images = images.to(device, non_blocking=non_blocking)
        labels = labels.to(device, non_blocking=non_blocking)
        _maybe_cuda_sync(device)

    h2d_time_sec = time.perf_counter() - h2d_start

    return images, labels, h2d_time_sec


def _run_compute_step(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    scaler: torch.amp.GradScaler,
    device: torch.device | None,
    amp_enabled: bool,
    simulated_compute_time_s: float,
) -> tuple[float, float, float, float, float]:
    compute_start = time.perf_counter()

    if simulated_compute_time_s > 0:
        time.sleep(simulated_compute_time_s)
        compute_time_sec = time.perf_counter() - compute_start
        return 0.0, compute_time_sec, 0.0, 0.0, 0.0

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

    return (
        loss_value,
        compute_time_sec,
        forward_time_sec,
        backward_time_sec,
        optimizer_step_time_sec,
    )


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
    device: torch.device | None = None,
    use_amp: bool = False,
    show_progress: bool = True,
    progress_desc: str | None = None,
    progress_leave: bool = False,
    on_step_end: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    amp_enabled = bool(use_amp and device is not None and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    batch_iter_obj = iter(batch_iter)
    start_time = time.perf_counter()
    steps_completed = 0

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

            images, labels, h2d_time_sec = _prepare_batch_for_training(
                batch,
                device=device,
            )

            (
                loss_value,
                compute_time_sec,
                forward_time_sec,
                backward_time_sec,
                optimizer_step_time_sec,
            ) = _run_compute_step(
                model=model,
                optimizer=optimizer,
                criterion=criterion,
                images=images,
                labels=labels,
                scaler=scaler,
                device=device,
                amp_enabled=amp_enabled,
                simulated_compute_time_s=simulated_compute_time_s,
            )

            step_time_sec = time.perf_counter() - step_start
            batch_size = int(images.shape[0])
            samples_per_sec = batch_size / max(step_time_sec, 1e-12)

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            _update_batchflow_runtime_feedback(
                batch_iter_obj=batch_iter_obj,
                data_time_meter=data_time_meter,
                compute_time_meter=compute_time_meter,
                batch_metrics=batch_metrics,
            )

            per_step_metrics = _make_per_step_metrics_row(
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

            if on_step_end is not None:
                on_step_end(per_step_metrics)

            steps_completed += 1

            progress.update(1)
            progress.set_postfix(
                step=step,
                warmup=per_step_metrics["warmup"],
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

    return {
        "steps_completed": steps_completed,
        "device": str(device) if device is not None else "cpu",
        "use_amp": int(amp_enabled),
        **resource_summary,
    }