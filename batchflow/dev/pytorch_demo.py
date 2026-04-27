from __future__ import annotations

import logging
import shutil
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from batchflow.common.utils import CsvLogger, SmoothedMeter
from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import coordinatorService
from batchflow.coordinator.store import coordinatorStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker


LOGGER = logging.getLogger("batchflow.demo")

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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s",)

    coordinator_addr = "127.0.0.1:50051"
    run_id = time.strftime("%Y%m%d_%H%M%S")
    warmup_steps = 2
    max_steps = 10
    # -------------------------------------------------------------------------
    # Start coordinator
    # -------------------------------------------------------------------------

    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=4,
        )
    )
    coordinator_service = coordinatorService(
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

    server = serve_grpc(coordinator_service, host="127.0.0.1", port=50051)
    LOGGER.info("coordinator gRPC server started at %s", coordinator_addr)

    # -------------------------------------------------------------------------
    # Start workers
    # -------------------------------------------------------------------------

    cache_root = Path("tmp") / f"batchflow_torch_demo_cache_{run_id}"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = [
        make_default_worker(
            coordinator_addr=coordinator_addr,
            cache_root=str(cache_root),
            worker_id="worker-a",
            fetch_host="127.0.0.1",
            fetch_port=60061,
        ),
        make_default_worker(
            coordinator_addr=coordinator_addr,
            cache_root=str(cache_root),
            worker_id="worker-b",
            fetch_host="127.0.0.1",
            fetch_port=60062,
        ),
    ]

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    # -------------------------------------------------------------------------
    # PyTorch integration
    # -------------------------------------------------------------------------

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

    # -------------------------------------------------------------------------
    # Model / optimizer
    # -------------------------------------------------------------------------

    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # -------------------------------------------------------------------------
    # Metrics
    # -------------------------------------------------------------------------

    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    metrics_path = Path("artifacts") / f"metrics_{run_id}.csv"
    csv_logger = CsvLogger(metrics_path)
    LOGGER.info("writing trainer metrics to %s", metrics_path.resolve())

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------

    try:
        model.train()
        loader_iter = iter(loader)
        step = 0

        while True:
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            try:
                batch = next(loader_iter)
            except StopIteration:
                break
            data_time_sec = time.perf_counter() - data_start

            compute_start = time.perf_counter()

            x = torch.stack(
                [batch["x"].float(), batch["x2"].float()],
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
                    "data_time=%.4fs compute_time=%.4fs step_time=%.4fs samples_per_sec=%.2f "
                    "avg_data_time=%.4fs avg_compute_time=%.4fs avg_step_time=%.4fs avg_samples_per_sec=%.2f"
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

            step += 1
            if step >= max_steps:
                break

        csv_logger.flush()

        # ---------------------------------------------------------------------
        # coordinator-side summary metrics
        # ---------------------------------------------------------------------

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
        close_fn = getattr(loader_iter, "close", None)
        if callable(close_fn):
            close_fn()
        csv_logger.close()
        for worker in workers:
            worker.stop()
        server.stop(0)


if __name__ == "__main__":
    main()