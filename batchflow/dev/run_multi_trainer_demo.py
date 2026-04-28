from __future__ import annotations

import argparse
import csv
import logging
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from batchflow.config.config_types import WorkerRuntimeConfig
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
from batchflow.dev.demo_trainer import make_demo_trainer
from batchflow.worker.grpc_runtime import make_worker


LOGGER = logging.getLogger("batchflow.dev.multi_trainer_demo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local multi-trainer BatchFlow demo."
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)

    parser.add_argument("--num-trainers", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--default-lookahead", type=int, default=16)

    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--records-per-shard", type=int, default=16)

    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=1.0)
    parser.add_argument("--cache-cost-threshold", type=float, default=8.0)
    parser.add_argument("--target-ready-batches", type=int, default=4)

    parser.add_argument("--cache-root", default="")
    parser.add_argument("--results-dir", default="demo_results")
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


def make_workers(
    *,
    args: argparse.Namespace,
    coordinator_addr: str,
    cache_root: Path,
):
    workers = []

    for worker_index in range(args.num_workers):
        worker_id = f"worker-{worker_index}"
        fetch_port = args.worker_start_port + worker_index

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


def run_trainer_thread(
    *,
    trainer,
    trainer_name: str,
    job_id: str,
    run_id: str,
    result_rows: list[dict[str, Any]],
    result_lock: threading.Lock,
) -> None:
    logger = logging.getLogger(f"batchflow.dev.{trainer_name}")

    start_time = time.perf_counter()
    status = "ok"
    error = ""

    try:
        logger.info("starting trainer=%s job_id=%s", trainer_name, job_id)
        trainer.run_until_done()
        logger.info("trainer=%s finished", trainer_name)

    except Exception as exc:
        status = "failed"
        error = repr(exc)
        logger.exception("trainer=%s failed", trainer_name)

    duration_sec = time.perf_counter() - start_time

    row = {
        "timestamp_unix": time.time(),
        "run_id": run_id,
        "trainer_name": trainer_name,
        "job_id": job_id,
        "status": status,
        "duration_sec": duration_sec,
        "error": error,
    }

    with result_lock:
        result_rows.append(row)


def main() -> None:
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(threadName)s] [%(name)s] %(message)s",
    )

    run_id = time.strftime("%Y%m%d_%H%M%S")
    coordinator_addr = f"{args.host}:{args.coordinator_port}"

    results_root = Path(args.results_dir) / f"multi_trainer_demo_{run_id}"
    results_root.mkdir(parents=True, exist_ok=True)

    if args.cache_root:
        cache_root = Path(args.cache_root)
    else:
        cache_root = Path("tmp") / f"batchflow_multi_trainer_demo_cache_{run_id}"

    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    LOGGER.info("results_dir=%s", results_root.resolve())
    LOGGER.info("cache_root=%s", cache_root.resolve())

    store = CoordinatorStore()

    batch_coordinator = BatchCoordinator(
        default_lookahead=args.default_lookahead,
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

    workers = make_workers(
        args=args,
        coordinator_addr=coordinator_addr,
        cache_root=cache_root,
    )

    trainer_rows: list[dict[str, Any]] = []
    trainer_rows_lock = threading.Lock()

    try:
        for worker in workers:
            worker.start()

        time.sleep(0.5)

        trainer_threads: list[threading.Thread] = []

        for trainer_index in range(args.num_trainers):
            job_id = f"demo-job-{trainer_index}"
            trainer_name = f"trainer-{trainer_index}"

            trainer = make_demo_trainer(
                coordinator_addr=coordinator_addr,
                job_id=job_id,
            )

            thread = threading.Thread(
                target=run_trainer_thread,
                kwargs={
                    "trainer": trainer,
                    "trainer_name": trainer_name,
                    "job_id": job_id,
                    "run_id": run_id,
                    "result_rows": trainer_rows,
                    "result_lock": trainer_rows_lock,
                },
                name=trainer_name,
                daemon=False,
            )

            trainer_threads.append(thread)

        for thread in trainer_threads:
            thread.start()

        for thread in trainer_threads:
            thread.join()

        coordinator_rows: list[dict[str, Any]] = []

        LOGGER.info("coordinator-side metrics summary:")

        for job in store.list_jobs():
            metrics = store.get_job_metrics(job.job_id)

            row = {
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

            coordinator_rows.append(row)

            LOGGER.info(
                (
                    "job_id=%s status=%s get_next=%s reusable_hits=%s "
                    "transient_hits=%s pending=%s materializations=%s "
                    "last_commit_at_ms=%s"
                ),
                row["job_id"],
                row["status"],
                row["get_next_batch_calls"],
                row["reusable_hits"],
                row["transient_hits"],
                row["pending_responses"],
                row["materializations"],
                row["last_commit_at_ms"],
            )

        write_csv(results_root / "trainer_summary.csv", trainer_rows)
        write_csv(results_root / "coordinator_metrics.csv", coordinator_rows)

        LOGGER.info("wrote trainer summary to %s", results_root / "trainer_summary.csv")
        LOGGER.info("wrote coordinator metrics to %s", results_root / "coordinator_metrics.csv")

        failed = [row for row in trainer_rows if row["status"] != "ok"]
        if failed:
            raise RuntimeError(f"{len(failed)} trainer(s) failed")

    finally:
        for worker in workers:
            worker.stop()

        server.stop(0)

        if cache_root.exists() and not args.keep_cache:
            shutil.rmtree(cache_root)


if __name__ == "__main__":
    main()