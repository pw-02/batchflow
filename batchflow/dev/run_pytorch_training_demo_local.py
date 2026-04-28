"""
PyTorch demo for BatchFlow using the synthetic demo dataset.

- Spins up a local coordinator
- Registers an in-memory demo manifest
- Starts local gRPC workers
- Trains a tiny PyTorch model through BatchFlowIterableDataset
- Logs throughput and timing metrics
"""

from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.common.utils import CsvLogger, SmoothedMeter
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
from batchflow.config.config_types import WorkerRuntimeConfig
from batchflow.trainer.pytorch_dataset import (
    BatchFlowIterableDataset,
    BatchFlowTorchConfig,
)
from batchflow.worker.grpc_runtime import make_worker


LOGGER = logging.getLogger("batchflow.dev.pytorch_demo_dataset")


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    coordinator_addr = "127.0.0.1:50051"
    run_id = time.strftime("%Y%m%d_%H%M%S")

    warmup_steps = 2
    max_steps = 10

    store = CoordinatorStore()

    batch_coordinator = BatchCoordinator(
        default_lookahead=16,
    )

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            candidate_window_size=8,
            reuse_threshold=1.0,
            cache_cost_threshold=8.0,
            target_ready_batches=4,
        )
    )

    coordinator_service = CoordinatorService(
        store=store,
        batch_coordinator=batch_coordinator,
        scheduler=scheduler,
    )

    manifest = build_demo_manifest(
        dataset_id="demo-dataset",
        dataset_version="v1",
        num_shards=8,
        records_per_shard=16,
        source_prefix="memory://demo",
    )
    coordinator_service.register_dataset(manifest)

    server = serve_grpc(
        coordinator_service,
        host="127.0.0.1",
        port=50051,
    )

    LOGGER.info("coordinator gRPC server started at %s", coordinator_addr)

    cache_root = Path("tmp") / f"batchflow_torch_demo_dataset_cache_{run_id}"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = [
        make_worker(
            config=WorkerRuntimeConfig(
                worker_id="worker-a",
                coordinator_addr=coordinator_addr,
                fetch_host="127.0.0.1",
                fetch_port=60061,
            ),
            cache_root=str(cache_root / "worker-a"),
        ),
        make_worker(
            config=WorkerRuntimeConfig(
                worker_id="worker-b",
                coordinator_addr=coordinator_addr,
                fetch_host="127.0.0.1",
                fetch_port=60062,
            ),
            cache_root=str(cache_root / "worker-b"),
        ),
    ]

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            coordinator_addr=coordinator_addr,
            job_id="",
            dataset_id="demo-dataset",
            dataset_version="v1",
            pipeline_id="demo-pipeline",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=4,
            lookahead_batches=16,
            request_poll_interval_seconds=0.05,
            coordinator_timeout_seconds=5.0,
            fetch_timeout_seconds=5.0,
            prefetch_batches=4,
            queue_get_timeout_seconds=0.5,
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
    )

    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    metrics_path = Path("demo_results") / f"demo_dataset_metrics_{run_id}.csv"
    csv_logger = CsvLogger(metrics_path)

    LOGGER.info("writing trainer metrics to %s", metrics_path.resolve())

    loader_iter = None

    try:
        model.train()
        loader_iter = iter(loader)

        for step in range(max_steps):
            step_start = time.perf_counter()

            data_start = time.perf_counter()

            try:
                batch = next(loader_iter)
            except StopIteration:
                break

            data_time_sec = time.perf_counter() - data_start

            compute_start = time.perf_counter()

            x = torch.stack(
                [
                    batch["x"].float(),
                    batch["x2"].float(),
                ],
                dim=1,
            )
            y = batch["label"].long()

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            compute_time_sec = time.perf_counter() - compute_start
            step_time_sec = time.perf_counter() - step_start

            batch_size = int(x.shape[0])
            samples_per_sec = batch_size / max(step_time_sec, 1e-12)
            current_lr = float(optimizer.param_groups[0]["lr"])
            is_warmup = step < warmup_steps

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            LOGGER.info(
                (
                    "step=%s batch_index=%s batch_size=%s warmup=%s "
                    "loss=%.4f lr=%.6f "
                    "data_time=%.4fs compute_time=%.4fs "
                    "step_time=%.4fs samples_per_sec=%.2f "
                    "avg_data_time=%.4fs avg_compute_time=%.4fs "
                    "avg_step_time=%.4fs avg_samples_per_sec=%.2f"
                ),
                step,
                batch["batch_index"],
                batch_size,
                is_warmup,
                float(loss.item()),
                current_lr,
                data_time_sec,
                compute_time_sec,
                step_time_sec,
                samples_per_sec,
                data_time_meter.avg,
                compute_time_meter.avg,
                step_time_meter.avg,
                throughput_meter.avg,
            )

            csv_logger.log(
                {
                    "timestamp_unix": time.time(),
                    "run_id": run_id,
                    "step": step,
                    "warmup": int(is_warmup),
                    "epoch": 0,
                    "batch_index": int(batch["batch_index"]),
                    "batch_id": str(batch.get("batch_id", "")),
                    "job_id": str(batch.get("job_id", "")),
                    "batch_size": batch_size,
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
                }
            )

            if step > 0 and step % 10 == 0:
                csv_logger.flush()

        csv_logger.flush()

        LOGGER.info("coordinator-side metrics summary:")

        for job in store.list_jobs():
            metrics = store.get_job_metrics(job.job_id)

            LOGGER.info(
                (
                    "job_id=%s status=%s "
                    "get_next_batch_calls=%s reusable_hits=%s transient_hits=%s "
                    "pending_responses=%s materializations=%s last_commit_at_ms=%s"
                ),
                job.job_id,
                getattr(job.status, "value", str(job.status)),
                metrics.get_next_batch_calls,
                metrics.reusable_hits,
                metrics.transient_hits,
                metrics.pending_responses,
                metrics.materializations,
                metrics.last_commit_at_ms,
            )

        LOGGER.info("cache_root=%s", cache_root.resolve())

    finally:
        if loader_iter is not None:
            close_fn = getattr(loader_iter, "close", None)
            if callable(close_fn):
                close_fn()
            del loader_iter

        csv_logger.close()

        for worker in workers:
            worker.stop()

        server.stop(0)

        #cleanup cache
        if cache_root.exists():
            shutil.rmtree(cache_root)

import argparse


def parse_args():
    parser = argparse.ArgumentParser()

    # --- general training ---
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--lookahead", type=int, default=16)
    parser.add_argument("--shuffle", action="store_true")

    # --- workers ---
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    # --- scheduler ---
    parser.add_argument("--reuse-threshold", type=float, default=1.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=4)

    # --- runtime ---
    parser.add_argument("--cache-root", type=str, default="tmp/batchflow_cache")



    return parser.parse_args()

if __name__ == "__main__":
    main()