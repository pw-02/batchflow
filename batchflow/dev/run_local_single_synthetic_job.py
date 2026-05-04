from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Any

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
    stop_all,
)
from batchflow.dev.synthetic_batch_client import SyntheticBatchClient


LOGGER = logging.getLogger("batchflow.dev.run_local_synthetic_job")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local synthetic BatchFlow job.",
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--lookahead-batches", type=int, default=5)
    parser.add_argument("--num-dataset-samples", type=int, default=10)
    parser.add_argument("--shuffle-dataset", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-batches", type=int, default=50)

    parser.add_argument("--request-poll-interval-seconds", type=float, default=0.2)
    parser.add_argument("--commit-delay-seconds", type=float, default=0.01)
    parser.add_argument("--fetch-timeout-seconds", type=float, default=30.0)

    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=10.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=4)

    parser.add_argument("--results-dir", default="results/synthetic_runs")

    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    args = parse_args()
    run_id = time.strftime("%Y%m%d_%H%M%S")

    results_root = Path(args.results_dir) / f"local_synthetic_job_{run_id}"
    runtime_dir = results_root / "runtime"

    results_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("results_dir=%s", results_root.resolve())
    LOGGER.info("runtime_dir=%s", runtime_dir.resolve())

    deployment_config = DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=args.host,
            port=args.coordinator_port,
            grpc_max_workers=max(4, args.num_workers + 1),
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

    dataset_config = DatasetConfig(
        dataset_id="synthetic-dataset",
        prefix_uri="memory://synthetic",
        split="train",
        transform_name=None,
        num_samples=args.num_dataset_samples,
        batch_size=args.batch_size,
        drop_last=False,
        shuffle=args.shuffle_dataset,
        seed=123,
    )

    handles = []

    try:
        handles = launch_colocated_batchflow(
            deployment_config=deployment_config,
            dataset_config=dataset_config,
            run_dir=runtime_dir,
        )

        time.sleep(1.0)

        client = SyntheticBatchClient(
            coordinator_address=deployment_config.coordinator.addr,
            dataset_id=dataset_config.dataset_id,
            lookahead_batches=args.lookahead_batches,
            request_poll_interval_seconds=args.request_poll_interval_seconds,
            commit_delay_seconds=args.commit_delay_seconds,
            fetch_timeout_seconds=args.fetch_timeout_seconds,
        )

        result = client.run(max_batches=args.max_batches)

        metrics_rows = result.metrics
        metrics_rows.sort(key=lambda row: row["timestamp_unix"])

        metrics_path = results_root / "metrics.csv"
        write_csv(metrics_path, metrics_rows)

        LOGGER.info("metrics_path=%s", metrics_path.resolve())
        LOGGER.info(
            "Synthetic job finished job_id=%s batches=%s samples=%s",
            result.job_id,
            result.batches_completed,
            result.samples_completed,
        )

    finally:
        stop_all(handles)
        LOGGER.info("Done: %s", results_root.resolve())


if __name__ == "__main__":
    main()