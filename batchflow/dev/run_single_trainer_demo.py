"""
Local development harness for BatchFlow.

- Spins up coordinator + workers
- Runs one demo trainer job
- Writes demo metrics to demo_results/
"""

from __future__ import annotations

import argparse
import csv
import logging
import shutil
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


LOGGER = logging.getLogger("batchflow.dev.single_trainer_demo")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a local single-trainer BatchFlow demo."
    )

    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=50051)

    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--worker-start-port", type=int, default=60061)

    parser.add_argument("--default-lookahead", type=int, default=16)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--records-per-shard", type=int, default=100)

    parser.add_argument("--candidate-window-size", type=int, default=8)
    parser.add_argument("--reuse-threshold", type=float, default=10.0)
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
    args = parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    run_id = time.strftime("%Y%m%d_%H%M%S")
    coordinator_addr = f"{args.host}:{args.coordinator_port}"

    results_root = Path(args.results_dir) / f"single_trainer_demo_{run_id}"
    results_root.mkdir(parents=True, exist_ok=True)

    if args.cache_root:
        cache_root = Path(args.cache_root)
    else:
        cache_root = Path("tmp") / f"batchflow_single_trainer_demo_cache_{run_id}"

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

    trainer_name = "trainer-0"
    job_id = "demo-job-0"
    trainer_status = "ok"
    trainer_error = ""
    trainer_start = time.perf_counter()

    try:
        for worker in workers:
            worker.start()

        time.sleep(0.5)

        trainer = make_demo_trainer(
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