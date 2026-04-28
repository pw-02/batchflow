"""
PyTorch demo for BatchFlow using the synthetic demo dataset.

Supports one or more concurrent trainer jobs.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import threading
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.common.utils import CsvLogger, SmoothedMeter
from batchflow.config.config_types import WorkerRuntimeConfig
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local PyTorch BatchFlow demo using the synthetic dataset."
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--lookahead", type=int, default=32)
    parser.add_argument("--shuffle", action="store_true", default=True)
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false")
    parser.add_argument("--seed", type=int, default=123)

    parser.add_argument("--num-trainers", type=int, default=2)

    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--records-per-shard", type=int, default=1000)

    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=1.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=4)

    parser.add_argument("--cache-root", default="")
    parser.add_argument("--results-dir", default="demo_results")
    parser.add_argument("--keep-cache", action="store_true")

    parser.add_argument("--fetch-timeout-seconds", type=float, default=5.0)
    parser.add_argument("--coordinator-timeout-seconds", type=float, default=5.0)
    parser.add_argument("--request-poll-interval-seconds", type=float, default=0.05)
    parser.add_argument("--prefetch-batches", type=int, default=4)
    parser.add_argument("--queue-get-timeout-seconds", type=float, default=0.5)

    return parser.parse_args()


def make_workers(
    *,
    args: argparse.Namespace,
    coordinator_addr: str,
    cache_root: Path,
):
    workers = []

    for worker_idx in range(args.num_workers):
        worker_id = f"worker-{worker_idx}"
        fetch_port = args.worker_start_port + worker_idx

        workers.append(
            make_worker(
                config=WorkerRuntimeConfig(
                    worker_id=worker_id,
                    coordinator_addr=coordinator_addr,
                    fetch_host=args.host,
                    fetch_port=fetch_port,
                ),
                cache_root=str(cache_root / worker_id),
            )
        )

    return workers


def run_trainer(
    *,
    trainer_index: int,
    args: argparse.Namespace,
    coordinator_addr: str,
    run_id: str,
) -> None:
    trainer_name = f"trainer-{trainer_index}"
    job_id = f"torch-job-{trainer_index}"

    logger = logging.getLogger(f"batchflow.dev.pytorch_demo_dataset.{trainer_name}")

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            coordinator_addr=coordinator_addr,
            job_id=job_id,
            dataset_id="demo-dataset",
            dataset_version="v1",
            pipeline_id="demo-pipeline",
            pipeline_version="v1",
            epoch=0,
            rank=trainer_index,
            world_size=args.num_trainers,
            batch_size=args.batch_size,
            drop_last=False,
            shuffle=args.shuffle,
            seed=args.seed,
            lookahead_batches=args.lookahead,
            request_poll_interval_seconds=args.request_poll_interval_seconds,
            coordinator_timeout_seconds=args.coordinator_timeout_seconds,
            fetch_timeout_seconds=args.fetch_timeout_seconds,
            prefetch_batches=args.prefetch_batches,
            queue_get_timeout_seconds=args.queue_get_timeout_seconds,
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

    metrics_path = (
        Path(args.results_dir)
        / f"demo_dataset_metrics_{run_id}"
    )
    metrics_path = Path.joinpath(metrics_path, f"{trainer_name}_metrics.csv")
    # Ensure the parent directory exists before creating the CsvLogger
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    csv_logger = CsvLogger(metrics_path)

    logger.info(
        "starting trainer=%s job_id=%s metrics_path=%s",
        trainer_name,
        job_id,
        metrics_path.resolve(),
    )

    loader_iter = None

    try:
        model.train()
        loader_iter = iter(loader)

        for step in range(args.max_steps):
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

            current_batch_size = int(x.shape[0])
            samples_per_sec = current_batch_size / max(step_time_sec, 1e-12)
            current_lr = float(optimizer.param_groups[0]["lr"])
            is_warmup = step < args.warmup_steps

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            logger.info(
                (
                    "trainer=%s step=%s batch_index=%s batch_size=%s warmup=%s "
                    "loss=%.4f lr=%.6f "
                    "data_time=%.4fs compute_time=%.4fs "
                    "step_time=%.4fs samples_per_sec=%.2f "
                    "avg_data_time=%.4fs avg_compute_time=%.4fs "
                    "avg_step_time=%.4fs avg_samples_per_sec=%.2f"
                ),
                trainer_name,
                step,
                batch["batch_index"],
                current_batch_size,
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
                    "trainer_index": trainer_index,
                    "trainer_name": trainer_name,
                    "job_id": job_id,
                    "step": step,
                    "warmup": int(is_warmup),
                    "epoch": 0,
                    "rank": trainer_index,
                    "world_size": args.num_trainers,
                    "batch_index": int(batch["batch_index"]),
                    "batch_id": str(batch.get("batch_id", "")),
                    "batch_size": current_batch_size,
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

        if loader_iter is not None:
            close_fn = getattr(loader_iter, "close", None)
            if callable(close_fn):
                close_fn()

        csv_logger.flush()
        logger.info("trainer=%s finished", trainer_name)

    finally:
        if loader_iter is not None:
            close_fn = getattr(loader_iter, "close", None)
            if callable(close_fn):
                close_fn()
            del loader_iter

        csv_logger.close()


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] [%(name)s] %(message)s",
    )

    coordinator_addr = f"{args.host}:{args.coordinator_port}"
    run_id = time.strftime("%Y%m%d_%H%M%S")

    store = CoordinatorStore()

    batch_coordinator = BatchCoordinator(
        default_lookahead=args.lookahead,
    )

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            candidate_window_size=args.candidate_window_size,
            reuse_threshold=args.reuse_threshold,
            cache_cost_threshold=args.cache_cost_threshold,
            target_ready_batches=args.target_ready_batches,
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
        num_shards=args.num_shards,
        records_per_shard=args.records_per_shard,
        source_prefix="memory://demo",
    )
    coordinator_service.register_dataset(manifest)

    server = serve_grpc(
        coordinator_service,
        host=args.host,
        port=args.coordinator_port,
    )

    LOGGER.info("coordinator gRPC server started at %s", coordinator_addr)

    if args.cache_root:
        cache_root = Path(args.cache_root)
    else:
        cache_root = Path("tmp") / f"batchflow_torch_demo_dataset_cache_{run_id}"

    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = make_workers(
        args=args,
        coordinator_addr=coordinator_addr,
        cache_root=cache_root,
    )

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    trainer_errors: list[BaseException] = []
    trainer_errors_lock = threading.Lock()

    def _run_trainer_with_error_capture(trainer_index: int) -> None:
        try:
            run_trainer(
                trainer_index=trainer_index,
                args=args,
                coordinator_addr=coordinator_addr,
                run_id=run_id,
            )
        except BaseException as exc:
            LOGGER.exception("trainer-%s failed", trainer_index)
            with trainer_errors_lock:
                trainer_errors.append(exc)

    trainer_threads = [
        threading.Thread(
            target=_run_trainer_with_error_capture,
            args=(trainer_index,),
            name=f"trainer-{trainer_index}",
            daemon=False,
        )
        for trainer_index in range(args.num_trainers)
    ]

    try:
        for thread in trainer_threads:
            thread.start()

        for thread in trainer_threads:
            thread.join()

        if trainer_errors:
            raise RuntimeError(f"{len(trainer_errors)} trainer(s) failed") from trainer_errors[0]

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
        for worker in workers:
            worker.stop()

        server.stop(0)

        if cache_root.exists() and not args.keep_cache:
            shutil.rmtree(cache_root)


if __name__ == "__main__":
    main()