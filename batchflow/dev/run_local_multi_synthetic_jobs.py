"""
- Spins up coordinator + workers
- Runs one or more synthetic jobs concurrently
- Supports running jobs as threads or processes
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
    setup_logging,
    stop_all,
)
from batchflow.dev.synthetic_json_client import SyntheticJSONClient


LOGGER = logging.getLogger("batchflow.dev.run_local_multi_synthetic_jobs")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one or more local synthetic BatchFlow jobs.",
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--num-jobs", type=int, default=2)
    parser.add_argument(
        "--job-mode",
        choices=["threads", "processes"],
        default="threads",
    )
    parser.add_argument(
        "--job-start-stagger-seconds",
        type=float,
        default=0.0,
        help="Delay between starting consecutive jobs.",
    )

    parser.add_argument("--lookahead-batches", type=int, default=16)
    parser.add_argument("--num-dataset-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--shuffle-dataset", action="store_true", default=False)
    parser.add_argument("--max-batches", type=int, default=125)

    parser.add_argument("--request-poll-interval-seconds", type=float, default=0.2)
    parser.add_argument("--commit-delay-seconds", type=float, default=0.01)
    parser.add_argument("--fetch-timeout-seconds", type=float, default=30.0)

    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=1.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=4)

    parser.add_argument("--results-dir", default="results/synthetic_runs")
    parser.add_argument("--log-level", default="INFO")

    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_synthetic_job(
    *,
    job_index: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int,
    run_id: str,
    start_delay_seconds: float,
    request_poll_interval_seconds: float,
    commit_delay_seconds: float,
    fetch_timeout_seconds: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    job_name = f"synthetic-job-{job_index}"
    job_id = f"synthetic-job-{job_index}"

    logger = logging.getLogger(f"batchflow.dev.{job_name}")

    if start_delay_seconds > 0:
        logger.info(
            "Delaying start job=%s delay=%.2fs",
            job_name,
            start_delay_seconds,
        )
        time.sleep(start_delay_seconds)

    start_time = time.perf_counter()

    try:
        client = SyntheticJSONClient(
            coordinator_address=coordinator_address,
            dataset_id=dataset_id,
            job_id=job_id,
            lookahead_batches=lookahead_batches,
            request_poll_interval_seconds=request_poll_interval_seconds,
            commit_delay_seconds=commit_delay_seconds,
            fetch_timeout_seconds=fetch_timeout_seconds,
        )

        logger.info("Starting synthetic job job_name=%s job_id=%s", job_name, job_id)

        result = client.run(max_batches=max_batches)

        duration_sec = time.perf_counter() - start_time

        metrics_rows = [
            {
                "run_id": run_id,
                "job_name": job_name,
                **row,
            }
            for row in result.metrics
        ]

        summary_row = {
            "timestamp_unix": time.time(),
            "run_id": run_id,
            "job_name": job_name,
            "job_id": result.job_id,
            "status": "ok",
            "duration_sec": duration_sec,
            "batches_completed": result.batches_completed,
            "samples_completed": result.samples_completed,
            "error": "",
            "start_delay_seconds": start_delay_seconds,
        }

        return metrics_rows, summary_row

    except Exception as exc:
        duration_sec = time.perf_counter() - start_time
        error = repr(exc)

        logger.exception("Synthetic job failed job_name=%s job_id=%s", job_name, job_id)

        return [], {
            "timestamp_unix": time.time(),
            "run_id": run_id,
            "job_name": job_name,
            "job_id": job_id,
            "status": "failed",
            "duration_sec": duration_sec,
            "batches_completed": 0,
            "samples_completed": 0,
            "error": error,
            "start_delay_seconds": start_delay_seconds,
        }


def run_job_thread_entry(
    *,
    job_index: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int,
    run_id: str,
    start_delay_seconds: float,
    request_poll_interval_seconds: float,
    commit_delay_seconds: float,
    fetch_timeout_seconds: float | None,
    result_queue: Queue,
) -> None:
    result_queue.put(
        run_synthetic_job(
            job_index=job_index,
            coordinator_address=coordinator_address,
            dataset_id=dataset_id,
            lookahead_batches=lookahead_batches,
            max_batches=max_batches,
            run_id=run_id,
            start_delay_seconds=start_delay_seconds,
            request_poll_interval_seconds=request_poll_interval_seconds,
            commit_delay_seconds=commit_delay_seconds,
            fetch_timeout_seconds=fetch_timeout_seconds,
        )
    )


def run_job_process_entry(
    *,
    job_index: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int,
    run_id: str,
    start_delay_seconds: float,
    request_poll_interval_seconds: float,
    commit_delay_seconds: float,
    fetch_timeout_seconds: float | None,
    result_queue: mp.Queue,
    log_level: str,
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(processName)s] [%(name)s] %(message)s",
        force=True,
    )

    result_queue.put(
        run_synthetic_job(
            job_index=job_index,
            coordinator_address=coordinator_address,
            dataset_id=dataset_id,
            lookahead_batches=lookahead_batches,
            max_batches=max_batches,
            run_id=run_id,
            start_delay_seconds=start_delay_seconds,
            request_poll_interval_seconds=request_poll_interval_seconds,
            commit_delay_seconds=commit_delay_seconds,
            fetch_timeout_seconds=fetch_timeout_seconds,
        )
    )


def run_jobs_as_threads(
    *,
    num_jobs: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int,
    run_id: str,
    job_start_stagger_seconds: float,
    request_poll_interval_seconds: float,
    commit_delay_seconds: float,
    fetch_timeout_seconds: float | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    result_queue: Queue = Queue()
    threads: list[threading.Thread] = []

    for job_index in range(num_jobs):
        start_delay = job_index * job_start_stagger_seconds

        thread = threading.Thread(
            target=run_job_thread_entry,
            kwargs={
                "job_index": job_index,
                "coordinator_address": coordinator_address,
                "dataset_id": dataset_id,
                "lookahead_batches": lookahead_batches,
                "max_batches": max_batches,
                "run_id": run_id,
                "start_delay_seconds": start_delay,
                "request_poll_interval_seconds": request_poll_interval_seconds,
                "commit_delay_seconds": commit_delay_seconds,
                "fetch_timeout_seconds": fetch_timeout_seconds,
                "result_queue": result_queue,
            },
            name=f"synthetic-job-{job_index}",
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
        job_metrics, job_summary = result_queue.get()
        metrics_rows.extend(job_metrics)
        summary_rows.append(job_summary)

    return metrics_rows, summary_rows


def run_jobs_as_processes(
    *,
    num_jobs: int,
    coordinator_address: str,
    dataset_id: str,
    lookahead_batches: int,
    max_batches: int,
    run_id: str,
    job_start_stagger_seconds: float,
    request_poll_interval_seconds: float,
    commit_delay_seconds: float,
    fetch_timeout_seconds: float | None,
    log_level: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes: list[mp.Process] = []

    for job_index in range(num_jobs):
        start_delay = job_index * job_start_stagger_seconds

        process = ctx.Process(
            target=run_job_process_entry,
            kwargs={
                "job_index": job_index,
                "coordinator_address": coordinator_address,
                "dataset_id": dataset_id,
                "lookahead_batches": lookahead_batches,
                "max_batches": max_batches,
                "run_id": run_id,
                "start_delay_seconds": start_delay,
                "request_poll_interval_seconds": request_poll_interval_seconds,
                "commit_delay_seconds": commit_delay_seconds,
                "fetch_timeout_seconds": fetch_timeout_seconds,
                "result_queue": result_queue,
                "log_level": log_level,
            },
            name=f"synthetic-job-{job_index}",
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
        job_metrics, job_summary = result_queue.get()
        metrics_rows.extend(job_metrics)
        summary_rows.append(job_summary)

    return metrics_rows, summary_rows


def main() -> None:
    args = parse_args()
    run_id = time.strftime("%Y%m%d_%H%M%S")

    results_root = Path(args.results_dir) / f"local_synthetic_jobs_{run_id}"
    runtime_dir = results_root / "runtime"

    results_root.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(
        base_dir=runtime_dir,
        level=args.log_level,
    )

    LOGGER.info("results_dir=%s", results_root.resolve())
    LOGGER.info("runtime_dir=%s", runtime_dir.resolve())
    LOGGER.info("job_mode=%s", args.job_mode)
    LOGGER.info("job_start_stagger_seconds=%s", args.job_start_stagger_seconds)

    deployment_config = DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=args.host,
            port=args.coordinator_port,
            grpc_max_workers=max(4, args.num_jobs + args.num_workers),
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
            log_level=args.log_level,
        )

        time.sleep(1.0)

        common_job_kwargs = {
            "num_jobs": args.num_jobs,
            "coordinator_address": deployment_config.coordinator.addr,
            "dataset_id": dataset_config.dataset_id,
            "lookahead_batches": args.lookahead_batches,
            "max_batches": args.max_batches,
            "run_id": run_id,
            "job_start_stagger_seconds": args.job_start_stagger_seconds,
            "request_poll_interval_seconds": args.request_poll_interval_seconds,
            "commit_delay_seconds": args.commit_delay_seconds,
            "fetch_timeout_seconds": args.fetch_timeout_seconds,
        }

        if args.job_mode == "threads":
            metrics_rows, summary_rows = run_jobs_as_threads(
                **common_job_kwargs,
            )
        else:
            metrics_rows, summary_rows = run_jobs_as_processes(
                **common_job_kwargs,
                log_level=args.log_level,
            )

        metrics_rows.sort(key=lambda row: row["timestamp_unix"])
        summary_rows.sort(key=lambda row: row["job_name"])

        metrics_path = results_root / "metrics.csv"
        summary_path = results_root / "summary.csv"

        write_csv(metrics_path, metrics_rows)
        write_csv(summary_path, summary_rows)

        failed = [row for row in summary_rows if row["status"] != "ok"]

        LOGGER.info("metrics_path=%s", metrics_path.resolve())
        LOGGER.info("summary_path=%s", summary_path.resolve())
        LOGGER.info(
            "Synthetic jobs finished jobs=%s failed=%s metrics_rows=%s",
            len(summary_rows),
            len(failed),
            len(metrics_rows),
        )

        if failed:
            raise RuntimeError(f"{len(failed)} synthetic job(s) failed")

    finally:
        stop_all(handles)
        LOGGER.info("Done: %s", results_root.resolve())


if __name__ == "__main__":
    mp.freeze_support()
    main()