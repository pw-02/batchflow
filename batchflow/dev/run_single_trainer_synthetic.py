"""
Local development harness for BatchFlow.

- Spins up coordinator + workers
- Runs one synthetic trainer job
- Writes synthetic metrics to synthetic_results/
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
import time
from pathlib import Path
from typing import Any
from batchflow.config.config_types import WorkerConfig
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_synthetic_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
from batchflow.dev.synthetic_trainer import make_synthetic_trainer
from batchflow.worker.worker_grpc_runtime import make_worker
from batchflow.deployment.launch_batchflow import launch_colocated_batchflow
from batchflow.config.config_types import (
    CoordinatorConfig,
    DatasetConfig,
    DeploymentConfig,
    WorkerConfig,
    SchedulerConfig,
    WorkerHostConfig,
)

LOGGER = logging.getLogger("batchflow.dev.single_trainer_synthetic")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local single-trainer BatchFlow synthetic.")

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)
    parser.add_argument("--num-workers", type=int, default=2)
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
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collect_coordinator_metrics(
    *,
    store: CoordinatorStore,
    run_id: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for job in store.list_jobs():
        metrics = store.get_job_metrics(job.job_id)

        rows.append(
            {
                "timestamp_unix": time.time(),
                "run_id": run_id,
                "job_id": job.job_id,
                "status": getattr(job.status, "value", str(job.status)),
                "get_next_batch_calls": metrics.get_next_batch_calls,
                "reusable_hits": metrics.reusable_hits,
                "transient_hits": metrics.transient_hits,
                "pending_responses": metrics.pending_responses,
                "materializations": metrics.materializations,
                "last_commit_at_ms": metrics.last_commit_at_ms,
            }
        )
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s [%(name)s] %(message)s",)
    
    args = parse_args()

    deploy_config = DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=args.host,
            port=args.coordinator_port,
            grpc_max_workers=1,
            scheduler=SchedulerConfig(
                candidate_window_size=args.candidate_window_size,
                reuse_threshold=args.reuse_threshold,
                cache_cost_threshold=args.cache_cost_threshold,
                target_ready_batches=args.target_ready_batches,
        )),
        worker_hosts=[
            WorkerHostConfig(
                id=f"worker-host",
                hostname=args.host,
                worker_count=args.num_workers,
                worker_port_start=args.worker_start_port,
                worker_config=WorkerConfig()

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

    launch_colocated_batchflow(
        deployment_config=deploy_config,
        dataset_config=dataset_config,
        run_dir=Path("synthetic_runs") / f"single_trainer_synthetic_{time.strftime('%Y%m%d_%H%M%S')}",   
    )

    run_id = time.strftime("%Y%m%d_%H%M%S")
    coordinator_addr = f"{args.host}:{args.coordinator_port}"
    results_root = Path(args.results_dir) / f"single_trainer_synthetic_{run_id}"
    results_root.mkdir(parents=True, exist_ok=True)
    LOGGER.info("results_dir=%s", results_root.resolve())

    trainer_name = "trainer-0"
    job_id = "synthetic-job-0"
    trainer_status = "ok"
    trainer_error = ""
    trainer_start = time.perf_counter()

    try:
        time.sleep(0.5)
        trainer = make_synthetic_trainer(
            coordinator_addr=coordinator_addr,
            job_id=job_id,
        )

        LOGGER.info("starting trainer=%s job_id=%s", trainer_name, job_id)
        trainer.run_until_done()
        LOGGER.info("trainer=%s finished", trainer_name)

    except BaseException as exc:
        trainer_status = "failed"
        trainer_error = repr(exc)
        LOGGER.exception("trainer failed")
        raise

    finally:
        trainer_duration_sec = time.perf_counter() - trainer_start

        trainer_rows = [
            {
                "timestamp_unix": time.time(),
                "run_id": run_id,
                "trainer_name": trainer_name,
                "job_id": job_id,
                "status": trainer_status,
                "duration_sec": trainer_duration_sec,
                "error": trainer_error,
            }
        ]

        coordinator_rows = collect_coordinator_metrics(
            store=store,
            run_id=run_id,
        )

        write_csv(results_root / "trainer_summary.csv", trainer_rows)
        write_csv(results_root / "coordinator_metrics.csv", coordinator_rows)

        LOGGER.info("wrote trainer summary to %s", results_root / "trainer_summary.csv")
        LOGGER.info(
            "wrote coordinator metrics to %s",
            results_root / "coordinator_metrics.csv",
        )

        for worker in workers:
            worker.stop()

        server.stop(0)

        if cache_root.exists() and not args.keep_cache:
            shutil.rmtree(cache_root)


if __name__ == "__main__":
    main()