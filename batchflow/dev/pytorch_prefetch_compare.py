from __future__ import annotations

import csv
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.planner.batch_planner import RollingBatchPlanner, build_demo_manifest
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker


LOGGER = logging.getLogger("batchflow.prefetch_compare")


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
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", newline="", encoding="utf-8")
        self._writer: csv.DictWriter[str] | None = None
        self._fieldnames: list[str] | None = None

    def log(self, row: dict[str, Any]) -> None:
        if self._writer is None:
            self._fieldnames = list(row.keys())
            self._writer = csv.DictWriter(self._file, fieldnames=self._fieldnames)
            self._writer.writeheader()

        assert self._fieldnames is not None
        missing = [name for name in self._fieldnames if name not in row]
        extra = [name for name in row if name not in self._fieldnames]
        if missing or extra:
            raise ValueError(
                f"CSV row schema mismatch. missing={missing}, extra={extra}, "
                f"expected={self._fieldnames}, got={list(row.keys())}"
            )

        self._writer.writerow(row)

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.flush()
        self._file.close()


def build_runtime(planner_port: int) -> tuple[PlannerStore, Any, list[Any]]:
    planner_addr = f"127.0.0.1:{planner_port}"

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=4,
        )
    )
    planner_service = PlannerService(
        store=store,
        batch_planner=batch_planner,
        scheduler=scheduler,
    )

    manifest = build_demo_manifest(
        dataset_id="demo-dataset",
        dataset_version="v1",
        num_shards=8,
        records_per_shard=16,
        source_prefix="memory://demo",
    )
    planner_service.register_dataset(manifest)

    server = serve_grpc(planner_service, host="127.0.0.1", port=planner_port)

    run_suffix = f"{planner_port}_{int(time.time() * 1000)}"
    cache_root = Path("tmp") / f"batchflow_prefetch_compare_{run_suffix}"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = [
        make_default_worker(
            planner_addr=planner_addr,
            cache_root=str(cache_root),
            worker_id=f"worker-a-{planner_port}",
            fetch_host="127.0.0.1",
            fetch_port=planner_port + 1000,
        ),
        make_default_worker(
            planner_addr=planner_addr,
            cache_root=str(cache_root),
            worker_id=f"worker-b-{planner_port}",
            fetch_host="127.0.0.1",
            fetch_port=planner_port + 1001,
        ),
    ]

    for worker in workers:
        worker.start()

    time.sleep(0.5)
    return store, server, workers


def run_single_experiment(
    *,
    planner_port: int,
    prefetch_batches: int,
    max_steps: int,
    warmup_steps: int,
    csv_logger: CsvLogger,
    run_label: str,
) -> None:
    planner_addr = f"127.0.0.1:{planner_port}"
    store, server, workers = build_runtime(planner_port)

    try:
        dataset = BatchFlowIterableDataset(
            BatchFlowTorchConfig(
                planner_addr=planner_addr,
                job_id=f"torch-compare-{run_label}",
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
                planner_timeout_seconds=5.0,
                fetch_timeout_seconds=5.0,
                prefetch_batches=prefetch_batches,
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

        LOGGER.info(
            "starting run_label=%s planner_addr=%s prefetch_batches=%s",
            run_label,
            planner_addr,
            prefetch_batches,
        )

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
                    "run=%s step=%s prefetch=%s batch_index=%s "
                    "loss=%.4f data=%.4fs compute=%.4fs step=%.4fs sps=%.2f"
                ),
                run_label,
                step,
                prefetch_batches,
                batch["batch_index"],
                float(loss.item()),
                data_time_sec,
                compute_time_sec,
                step_time_sec,
                samples_per_sec,
            )

            csv_logger.log(
                {
                    "timestamp_unix": time.time(),
                    "run_label": run_label,
                    "planner_port": planner_port,
                    "prefetch_batches": prefetch_batches,
                    "step": step,
                    "warmup": int(is_warmup),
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

            step += 1
            if step >= max_steps:
                break

        csv_logger.flush()

        for job in store.list_jobs():
            metrics = store.get_job_metrics(job.job_id)
            LOGGER.info(
                (
                    "run=%s summary job_id=%s status=%s prefetch=%s "
                    "get_next=%s reusable_hits=%s transient_hits=%s "
                    "pending=%s materializations=%s"
                ),
                run_label,
                job.job_id,
                getattr(job.status, "value", str(job.status)),
                prefetch_batches,
                metrics.get_next_batch_calls,
                metrics.reusable_hits,
                metrics.transient_hits,
                metrics.pending_responses,
                metrics.materializations,
            )

    finally:
        for worker in workers:
            worker.stop()
        server.stop(0)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    warmup_steps = 2
    max_steps = 20
    run_id = time.strftime("%Y%m%d_%H%M%S")

    out_path = Path("artifacts") / f"prefetch_compare_{run_id}.csv"
    csv_logger = CsvLogger(out_path)

    try:
        run_single_experiment(
            planner_port=50051,
            prefetch_batches=1,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            csv_logger=csv_logger,
            run_label="prefetch_1",
        )

        run_single_experiment(
            planner_port=50061,
            prefetch_batches=4,
            max_steps=max_steps,
            warmup_steps=warmup_steps,
            csv_logger=csv_logger,
            run_label="prefetch_4",
        )
    finally:
        csv_logger.close()

    LOGGER.info("wrote comparison metrics to %s", out_path.resolve())
    LOGGER.info(
        "for a clean comparison, compare rows where warmup=0 and group by prefetch_batches"
    )


if __name__ == "__main__":
    main()