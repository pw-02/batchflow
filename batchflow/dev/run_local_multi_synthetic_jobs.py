"""
- Spins up coordinator + workers
- Runs multiple synthetic batch client jobs concurrently
- Supports running clients as threads or processes
- Writes synthetic metrics to results/synthetic_runs/
"""

from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing as mp
import threading
import time
from pathlib import Path
from queue import Queue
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


LOGGER = logging.getLogger("batchflow.dev.run_local_multi_synthetic_jobs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple local synthetic BatchFlow jobs.",
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--num-clients", type=int, default=2)
    parser.add_argument(
        "--client-mode",
        choices=["threads", "processes"],
        default="threads",
    )
    parser.add_argument(
        "--client-start-stagger-seconds",
        type=float,
        default=10.0,
    )

    parser.add_argument("--default-lookahead", type=int, default=16)
    parser.add_argument("--num-dataset-samples", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--shuffle-dataset", action="store_true", default=False)

    parser.add_argument("--max-batches", type=int, default=50)

    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=1.0)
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


def run_client_job(
    *,
    client_index: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int | None,
    run_id: str,
    start_delay_seconds: float,

) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    

    client_name = f"synthetic-client-{client_index}"
    job_id = f"synthetic-job-{client_index}"

    logger = logging.getLogger(f"batchflow.dev.{client_name}")


    if start_delay_seconds > 0:
        logger.info(
            "Delaying start client=%s delay=%.2fs",
            client_name,
            start_delay_seconds,
        )
        time.sleep(start_delay_seconds)

    start_time = time.perf_counter()
    status = "ok"
    error = ""
    try:
        client = SyntheticBatchClient(
            coordinator_address=coordinator_address,
            dataset_id=dataset_id,
            job_id=job_id,
            lookahead_batches=lookahead_batches,
        )

        logger.info("Starting client=%s job_id=%s", client_name, job_id)

        result = client.run(max_batches=max_batches)

        duration_sec = time.perf_counter() - start_time

        metrics_rows = [
            {
                "run_id": run_id,
                "client_name": client_name,
                **row,
            }
            for row in result.metrics
        ]

        summary_row = {
            "timestamp_unix": time.time(),
            "run_id": run_id,
            "client_name": client_name,
            "job_id": result.job_id,
            "status": status,
            "duration_sec": duration_sec,
            "batches_completed": result.batches_completed,
            "samples_completed": result.samples_completed,
            "error": error,
        }

        return metrics_rows, summary_row

    except Exception as exc:
        duration_sec = time.perf_counter() - start_time
        status = "failed"
        error = repr(exc)

        logger.exception("Client failed client=%s job_id=%s", client_name, job_id)

        return [], {
            "timestamp_unix": time.time(),
            "run_id": run_id,
            "client_name": client_name,
            "job_id": job_id,
            "status": status,
            "duration_sec": duration_sec,
            "batches_completed": 0,
            "samples_completed": 0,
            "error": error,
        }


def run_client_thread_entry(
    *,
    client_index: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int | None,
    run_id: str,
    start_delay_seconds: float,
    result_queue: Queue,
) -> None:
    result_queue.put(
        run_client_job(
            client_index=client_index,
            coordinator_address=coordinator_address,
            dataset_id=dataset_id,
            lookahead_batches=lookahead_batches,
            max_batches=max_batches,
            run_id=run_id,
            start_delay_seconds=start_delay_seconds,
        )
    )


def run_client_process_entry(
    *,
    client_index: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int | None,
    run_id: str,
    start_delay_seconds: float,
    result_queue: mp.Queue,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(processName)s] [%(name)s] %(message)s",
    )

    result_queue.put(
        run_client_job(
            client_index=client_index,
            coordinator_address=coordinator_address,
            dataset_id=dataset_id,
            lookahead_batches=lookahead_batches,
            max_batches=max_batches,
            run_id=run_id,
            start_delay_seconds=start_delay_seconds,
        )
    )


def run_clients_as_threads(
    *,
    num_clients: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int | None,
    run_id: str,
    client_start_stagger_seconds: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    result_queue: Queue = Queue()
    threads: list[threading.Thread] = []

    for client_index in range(num_clients):
        start_delay = client_index * client_start_stagger_seconds

        thread = threading.Thread(
            target=run_client_thread_entry,
            kwargs={
                "client_index": client_index,
                "coordinator_address": coordinator_address,
                "dataset_id": dataset_id,
                "lookahead_batches": lookahead_batches,
                "max_batches": max_batches,
                "run_id": run_id,
                "start_delay_seconds": start_delay,
                "result_queue": result_queue,
            },
            name=f"synthetic-client-{client_index}",
            daemon=False,
        )
        threads.append(thread)

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    metrics_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    while not result_queue.empty():
        client_metrics, client_summary = result_queue.get()
        metrics_rows.extend(client_metrics)
        summary_rows.append(client_summary)

    return metrics_rows, summary_rows


def run_clients_as_processes(
    *,
    num_clients: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int | None,
    run_id: str,
    client_start_stagger_seconds: float = 0.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes: list[mp.Process] = []
    for client_index in range(num_clients):
        start_delay = client_index * client_start_stagger_seconds

        process = ctx.Process(
            target=run_client_process_entry,
            kwargs={
                "client_index": client_index,
                "coordinator_address": coordinator_address,
                "dataset_id": dataset_id,
                "lookahead_batches": lookahead_batches,
                "max_batches": max_batches,
                "run_id": run_id,
                "start_delay_seconds": start_delay,
                "result_queue": result_queue,
            },
            name=f"synthetic-client-{client_index}",
            daemon=False,
        )
        processes.append(process)

    for process in processes:
        process.start()

    for process in processes:
        process.join()

    metrics_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for _ in processes:
        client_metrics, client_summary = result_queue.get()
        metrics_rows.extend(client_metrics)
        summary_rows.append(client_summary)

    return metrics_rows, summary_rows


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] [%(name)s] %(message)s",
    )

    run_id = time.strftime("%Y%m%d_%H%M%S")

    results_root = Path(args.results_dir) / f"local_multi_synthetic_jobs_{run_id}"
    runtime_dir = results_root / "runtime"

    results_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    LOGGER.info("results_dir=%s", results_root.resolve())
    LOGGER.info("runtime_dir=%s", runtime_dir.resolve())
    LOGGER.info("client_mode=%s", args.client_mode)

    deployment_config = DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=args.host,
            port=args.coordinator_port,
            grpc_max_workers=max(4, args.num_clients),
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

        if args.client_mode == "threads":
            metrics_rows, summary_rows = run_clients_as_threads(
                num_clients=args.num_clients,
                coordinator_address=deployment_config.coordinator.addr,
                dataset_id=dataset_config.dataset_id,
                lookahead_batches=args.default_lookahead,
                max_batches=args.max_batches,
                run_id=run_id,
                client_start_stagger_seconds=args.client_start_stagger_seconds,
            )
        else:
            metrics_rows, summary_rows = run_clients_as_processes(
                num_clients=args.num_clients,
                coordinator_address=deployment_config.coordinator.addr,
                dataset_id=dataset_config.dataset_id,
                lookahead_batches=args.default_lookahead,
                max_batches=args.max_batches,
                run_id=run_id,
                client_start_stagger_seconds=args.client_start_stagger_seconds,
            )
        
        #sort mettic rows by timestamp
        metrics_rows.sort(key=lambda row: row["timestamp_unix"])

        write_csv(results_root / "metrics.csv", metrics_rows)
        write_csv(results_root / "summary.csv", summary_rows)

        failed = [row for row in summary_rows if row["status"] != "ok"]

        LOGGER.info(
            "Synthetic jobs finished clients=%s failed=%s metrics_rows=%s",
            len(summary_rows),
            len(failed),
            len(metrics_rows),
        )

        if failed:
            raise RuntimeError(f"{len(failed)} synthetic client(s) failed")

    finally:
        stop_all(handles)
        LOGGER.info("Done: %s", results_root.resolve())


if __name__ == "__main__":
    main()