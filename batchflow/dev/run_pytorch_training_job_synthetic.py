"""
Run one or more local PyTorch training jobs against a BatchFlow synthetic torch dataset.
"""

from __future__ import annotations

import argparse
import csv
import logging
import threading
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.config.config_types import (
    CoordinatorConfig,
    DatasetConfig,
    DeploymentConfig,
    SchedulerConfig,
    WorkerConfig,
    WorkerHostConfig,
)
from batchflow.deployment.launch_batchflow import (
    launch_colocated_batchflow,
    setup_logging,
    stop_all,
)
from batchflow.integrations.pytorch.config import BatchFlowTorchConfig
from batchflow.integrations.pytorch.iterable_dataset import BatchFlowIterableDataset

LOGGER = logging.getLogger("batchflow.dev.pytorch_synthetic_training")

class SmoothedMeter:
    def __init__(self, window_size: int = 20) -> None:
        self.window_size = window_size
        self.values: list[float] = []

    def update(self, value: float) -> None:
        self.values.append(float(value))

        if len(self.values) > self.window_size:
            self.values.pop(0)

    @property
    def avg(self) -> float:
        if not self.values:
            return 0.0

        return sum(self.values) / len(self.values)


class CsvLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = None
        self._writer: csv.DictWriter | None = None

    def log(self, row: dict[str, Any]) -> None:
        if self._file is None:
            self._file = self.path.open("w", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._file, fieldnames=list(row.keys()))
            self._writer.writeheader()

        assert self._writer is not None
        self._writer.writerow(row)

    def flush(self) -> None:
        if self._file is not None:
            self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._writer = None


class TinyInputModel(nn.Module):
    def __init__(
        self,
        *,
        input_shape: tuple[int, ...],
        num_classes: int,
    ) -> None:
        super().__init__()

        input_dim = 1
        for dim in input_shape:
            input_dim *= dim

        hidden_dim = min(256, max(32, input_dim))

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_input_shape(value: str) -> tuple[int, ...]:
    try:
        shape = tuple(
            int(part.strip())
            for part in value.split(",")
            if part.strip()
        )
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid input shape {value!r}; expected format like '128' or '3,32,32'"
        ) from exc

    if not shape:
        raise argparse.ArgumentTypeError("input shape must be non-empty")

    if any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError(
            f"input shape dimensions must be > 0, got {shape}"
        )

    return shape


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run local PyTorch training jobs with BatchFlow over an in-memory "
            "synthetic torch dataset."
        ),
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--dataset-id", default="synthetic-torch-dataset")
    parser.add_argument("--prefix-uri", default="memory://synthetic-torch")
    parser.add_argument("--num-dataset-samples", type=int, default=10_000)
    parser.add_argument("--input-shape", type=parse_input_shape, default=(3, 32, 32))
    parser.add_argument("--num-classes", type=int, default=10)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--drop-last", action="store_true", default=False)
    parser.add_argument("--shuffle", action="store_true", default=True)
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument("--num-jobs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--lookahead-batches", type=int, default=16)

    parser.add_argument("--max-ready-batches", type=int, default=4)
    parser.add_argument("--parallel-fetch-workers", type=int, default=1)
    parser.add_argument("--request-poll-interval-seconds", type=float, default=0.05)
    parser.add_argument("--fetch-timeout-seconds", type=float, default=30.0)
    parser.add_argument("--ready-queue-timeout-seconds", type=float, default=0.5)
    parser.add_argument("--no-pin-memory", dest="pin_memory", action="store_false")
    parser.set_defaults(pin_memory=True)

    parser.add_argument("--candidate-window-size", type=int, default=32)
    parser.add_argument("--reuse-threshold", type=float, default=1.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=16)

    parser.add_argument("--results-dir", default="results/pytorch_synthetic_runs")
    parser.add_argument("--log-level", default="INFO")

    return parser.parse_args()


def make_deployment_config(args: argparse.Namespace) -> DeploymentConfig:
    return DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=args.host,
            port=args.coordinator_port,
            grpc_max_workers=max(8, args.num_jobs + args.num_workers + 2),
            default_lookahead=args.lookahead_batches,
            scheduler=SchedulerConfig(
                candidate_window_size=args.candidate_window_size,
                reuse_threshold=args.reuse_threshold,
                cache_cost_threshold=args.cache_cost_threshold,
                target_ready_batches=args.target_ready_batches,
            ),
        ),
        worker_hosts=[
            WorkerHostConfig(
                id="local",
                hostname=args.host,
                worker_count=args.num_workers,
                worker_port_start=args.worker_start_port,
                worker_config=WorkerConfig(),
            )
        ],
    )


def make_dataset_config(args: argparse.Namespace) -> DatasetConfig:
    return DatasetConfig(
        dataset_id=args.dataset_id,
        prefix_uri=args.prefix_uri,
        split="train",
        transform_name=None,
        num_samples=args.num_dataset_samples,
        batch_size=args.batch_size,
        drop_last=args.drop_last,
        shuffle=args.shuffle,
        seed=args.seed,
        input_shape=args.input_shape,
        num_classes=args.num_classes,
    )


def make_torch_dataset(
    *,
    args: argparse.Namespace,
    coordinator_address: str,
    job_index: int,
) -> BatchFlowIterableDataset:
    config = BatchFlowTorchConfig(
        coordinator_address=coordinator_address,
        dataset_id=args.dataset_id,
        job_id=f"torch-synthetic-job-{job_index}",
        max_batches=args.warmup_steps + args.max_steps,
        lookahead_batches=args.lookahead_batches,
        request_poll_interval_seconds=args.request_poll_interval_seconds,
        fetch_timeout_seconds=args.fetch_timeout_seconds,
        max_ready_batches=args.max_ready_batches,
        parallel_fetch_workers=args.parallel_fetch_workers,
        ready_queue_timeout_seconds=args.ready_queue_timeout_seconds,
        pin_memory=args.pin_memory,
        finish_job_on_close=True,
        log_interval_seconds=2.0,
        log_every_n_batches=20,
        log_trainer_waits=True,
        log_pending_batch_every_n_polls=50,
    )

    return BatchFlowIterableDataset(config)


def get_inputs_and_labels(batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    inputs = batch["x"]
    labels = batch["label"]

    if not torch.is_tensor(inputs):
        raise TypeError(
            f"expected batch['x'] to be a tensor, got {type(inputs).__name__}"
        )

    if not torch.is_tensor(labels):
        raise TypeError(
            f"expected batch['label'] to be a tensor, got {type(labels).__name__}"
        )

    return inputs.float(), labels.long()


def run_training_job(
    *,
    job_index: int,
    args: argparse.Namespace,
    coordinator_address: str,
    run_id: str,
    results_root: Path,
) -> None:
    job_name = f"training-job-{job_index}"
    job_id = f"torch-synthetic-job-{job_index}"
    logger = logging.getLogger(f"batchflow.dev.pytorch_synthetic_training.{job_name}")

    dataset = make_torch_dataset(
        args=args,
        coordinator_address=coordinator_address,
        job_index=job_index,
    )

    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
    )

    model = TinyInputModel(
        input_shape=args.input_shape,
        num_classes=args.num_classes,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    metrics_path = results_root / f"metrics_{job_name}.csv"
    csv_logger = CsvLogger(metrics_path)

    logger.info(
        "Starting synthetic training job job_name=%s job_id=%s metrics_path=%s",
        job_name,
        job_id,
        metrics_path.resolve(),
    )

    loader_iter = None

    try:
        model.train()
        loader_iter = iter(loader)

        total_steps = args.warmup_steps + args.max_steps

        for step in range(total_steps):
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            batch = next(loader_iter)
            data_time_sec = time.perf_counter() - data_start

            inputs, labels = get_inputs_and_labels(batch)

            compute_start = time.perf_counter()

            logits = model(inputs)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            compute_time_sec = time.perf_counter() - compute_start
            step_time_sec = time.perf_counter() - step_start

            current_batch_size = int(inputs.shape[0])
            samples_per_sec = current_batch_size / max(step_time_sec, 1e-12)
            current_lr = float(optimizer.param_groups[0]["lr"])
            is_warmup = step < args.warmup_steps

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            data_bottleneck_percent = (
                100.0 * data_time_sec / max(step_time_sec, 1e-12)
            )

            logger.info(
                "job_name=%s step=%s batch_size=%s warmup=%s "
                "loss=%.4f data_time=%.4fs compute_time=%.4fs "
                "step_time=%.4fs samples_per_sec=%.2f "
                "batch_id=%s cache=%s wait=%.4fs fetch=%.4fs decode=%.4fs",
                job_name,
                step,
                current_batch_size,
                is_warmup,
                float(loss.item()),
                data_time_sec,
                compute_time_sec,
                step_time_sec,
                samples_per_sec,
                batch.get("batch_id", ""),
                batch.get("client_cache_result", ""),
                float(batch.get("coordinator_wait_total_time_sec", 0.0)),
                float(batch.get("fetch_time_sec", 0.0)),
                float(batch.get("trainer_decode_time_sec", 0.0)),
            )

            csv_logger.log(
                {
                    "timestamp_unix": time.time(),
                    "run_id": run_id,
                    "job_index": job_index,
                    "job_name": job_name,
                    "job_id": job_id,
                    "step": step,
                    "warmup": int(is_warmup),
                    "batchflow_batch_id": batch.get("batch_id", ""),
                    "batch_index": batch.get("batch_index", -1),
                    "epoch": batch.get("epoch", -1),
                    "batch_size": current_batch_size,
                    "input_shape": str(tuple(inputs.shape[1:])),
                    "loss": float(loss.item()),
                    "lr": current_lr,
                    "data_time_sec": data_time_sec,
                    "compute_time_sec": compute_time_sec,
                    "step_time_sec": step_time_sec,
                    "samples_per_sec": samples_per_sec,
                    "avg_data_time_sec": data_time_meter.avg,
                    "avg_compute_time_sec": compute_time_meter.avg,
                    "avg_step_time_sec": step_time_meter.avg,
                    "avg_samples_per_sec": throughput_meter.avg,
                    "data_bottleneck_percent": data_bottleneck_percent,
                    "handle_status": batch.get("handle_status", ""),
                    "cache_result": batch.get("cache_result", ""),
                    "client_cache_result": batch.get("client_cache_result", ""),
                    "pending_polls_before_batch": batch.get(
                        "pending_polls_before_batch",
                        0,
                    ),
                    "coordinator_wait_total_time_sec": batch.get(
                        "coordinator_wait_total_time_sec",
                        0.0,
                    ),
                    "coordinator_rpc_time_sec": batch.get(
                        "coordinator_rpc_time_sec",
                        0.0,
                    ),
                    "coordinator_sleep_time_sec": batch.get(
                        "coordinator_sleep_time_sec",
                        0.0,
                    ),
                    "fetch_time_sec": batch.get("fetch_time_sec", 0.0),
                    "trainer_decode_time_sec": batch.get(
                        "trainer_decode_time_sec",
                        0.0,
                    ),
                    "trainer_pin_time_sec": batch.get("trainer_pin_time_sec", 0.0),
                    "payload_bytes": batch.get("payload_bytes", 0),
                    "prefetch_queue_size_before_put": batch.get(
                        "prefetch_queue_size_before_put",
                        0,
                    ),
                    "trainer_queue_size_after_get": batch.get(
                        "trainer_queue_size_after_get",
                        0,
                    ),
                    "trainer_queue_empty_events": batch.get(
                        "trainer_queue_empty_events",
                        0,
                    ),
                }
            )

            update_metrics = getattr(loader_iter, "update_runtime_metrics", None)
            if callable(update_metrics):
                update_metrics(
                    data_bottleneck_percent=data_bottleneck_percent,
                    avg_data_time_sec=data_time_meter.avg,
                    avg_compute_time_sec=compute_time_meter.avg,
                    avg_coordinator_wait_total_time_sec=float(
                        batch.get("coordinator_wait_total_time_sec", 0.0)
                    ),
                    avg_coordinator_pending_polls=float(
                        batch.get("pending_polls_before_batch", 0)
                    ),
                )

            if step > 0 and step % 10 == 0:
                csv_logger.flush()

        logger.info("Training job finished job_name=%s job_id=%s", job_name, job_id)

    finally:
        if loader_iter is not None:
            close_fn = getattr(loader_iter, "close", None)
            if callable(close_fn):
                close_fn()

        csv_logger.flush()
        csv_logger.close()


def main() -> None:
    args = parse_args()
    run_id = time.strftime("%Y%m%d_%H%M%S")

    results_root = Path(args.results_dir) / f"pytorch_synthetic_training_{run_id}"
    runtime_dir = results_root / "runtime"

    results_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(
        base_dir=runtime_dir,
        level=args.log_level,
    )

    LOGGER.info("results_dir=%s", results_root.resolve())
    LOGGER.info("runtime_dir=%s", runtime_dir.resolve())
    LOGGER.info("num_jobs=%s", args.num_jobs)
    LOGGER.info("input_shape=%s num_classes=%s", args.input_shape, args.num_classes)

    deployment_config = make_deployment_config(args)
    dataset_config = make_dataset_config(args)

    handles = []

    try:
        handles = launch_colocated_batchflow(
            deployment_config=deployment_config,
            dataset_config=dataset_config,
            run_dir=runtime_dir,
            log_level=args.log_level,
        )

        time.sleep(1.0)

        coordinator_address = deployment_config.coordinator.addr

        job_errors: list[BaseException] = []
        job_errors_lock = threading.Lock()

        def _run_job_with_error_capture(job_index: int) -> None:
            try:
                run_training_job(
                    job_index=job_index,
                    args=args,
                    coordinator_address=coordinator_address,
                    run_id=run_id,
                    results_root=results_root,
                )
            except BaseException as exc:
                LOGGER.exception("training-job-%s failed", job_index)
                with job_errors_lock:
                    job_errors.append(exc)

        training_threads = [
            threading.Thread(
                target=_run_job_with_error_capture,
                args=(job_index,),
                name=f"training-job-{job_index}",
                daemon=False,
            )
            for job_index in range(args.num_jobs)
        ]

        for thread in training_threads:
            thread.start()

        for thread in training_threads:
            thread.join()

        if job_errors:
            raise RuntimeError(
                f"{len(job_errors)} synthetic training job(s) failed"
            ) from job_errors[0]

        LOGGER.info("All synthetic training jobs finished")

    finally:
        stop_all(handles)
        LOGGER.info("Done: %s", results_root.resolve())


if __name__ == "__main__":
    main()