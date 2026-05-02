"""
Local development harness for BatchFlow.

- Spins up coordinator + workers
- Runs one synthetic trainer job
- Writes synthetic metrics to results/synthetic_runs/
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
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
from batchflow.dev.synthetic_trainer import SyntheticTrainerClient
from batchflow.deployment.launch_batchflow import (
    launch_colocated_batchflow,
    stop_all,
)


LOGGER = logging.getLogger("batchflow.dev.single_trainer_synthetic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local single-trainer BatchFlow synthetic job.",
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-start-port", type=int, default=60061)
    parser.add_argument("--default-lookahead", type=int, default=16)
    parser.add_argument("--num-dataset-samples", type=int, default=8)
    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=10.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=4)
    parser.add_argument("--cache-root", default="")
    parser.add_argument("--results-dir", default="results/synthetic_runs")
    parser.add_argument("--keep-cache", action="store_true")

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

    results_root = Path(args.results_dir) / f"single_trainer_synthetic_{run_id}"
    runtime_dir = results_root / "runtime"
    cache_root = (
        Path(args.cache_root)
        if args.cache_root
        else results_root / "worker_cache"
    )

    results_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)

    LOGGER.info("results_dir=%s", results_root.resolve())
    LOGGER.info("runtime_dir=%s", runtime_dir.resolve())
    LOGGER.info("cache_root=%s", cache_root.resolve())

    deployment_config = DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=args.host,
            port=args.coordinator_port,
            grpc_max_workers=1,
            default_lookahead=args.default_lookahead,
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
                cache_dir=str(cache_root),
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
    )

    handles = []

    try:
        handles = launch_colocated_batchflow(
            deployment_config=deployment_config,
            dataset_config=dataset_config,
            run_dir=runtime_dir,
        )
        
        time.sleep(5.0)

        trainer = SyntheticTrainerClient(
            coordinator_address=deployment_config.coordinator.addr,
            dataset_id=dataset_config.dataset_id,
            batch_size=4,
        )

        trainer_result = trainer.run()
        
        write_csv(
            results_root / "trainer_metrics.csv",
            trainer_result.metrics_rows,
        )

        LOGGER.info("Synthetic trainer finished")

    finally:
        stop_all(handles)

        if not args.keep_cache and cache_root.exists():
            shutil.rmtree(cache_root)

        LOGGER.info("Done: %s", results_root.resolve())


if __name__ == "__main__":
    main()