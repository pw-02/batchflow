"""
Local development harness for BatchFlow.

- Spins up coordinator + workers
- Runs two demo trainer jobs concurrently
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
from batchflow.config.config_types import WorkerRuntimeConfig
from batchflow.dev.demo_trainer import make_demo_trainer
from batchflow.worker.grpc_runtime import make_worker


def run_trainer_thread(trainer, name: str) -> None:
    logger = logging.getLogger("batchflow.dev")

    try:
        logger.info("starting trainer %s", name)
        trainer.run_until_done()
        logger.info("trainer %s finished", name)
    except Exception:
        logger.exception("trainer %s failed", name)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    logger = logging.getLogger("batchflow.dev")
    coordinator_addr = "127.0.0.1:50051"

    store = CoordinatorStore()
    batch_coordinator = BatchCoordinator(default_lookahead=16)

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            candidate_window_size=8,
            reuse_threshold=1.0,
            cache_cost_threshold=8.0,
            target_ready_batches=4,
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
        num_shards=8,
        records_per_shard=16,
        source_prefix="memory://demo",
    )
    coordinator_service.register_dataset(manifest)

    server = serve_grpc(
        coordinator_service,
        host="127.0.0.1",
        port=50051,
    )
    logger.info("coordinator gRPC server started at %s", coordinator_addr)

    cache_root = Path("tmp/batchflow_dev_cache_grpc_multi")
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = [
        make_worker(
            config=WorkerRuntimeConfig(
                worker_id="worker-a",
                coordinator_addr=coordinator_addr,
                fetch_host="127.0.0.1",
                fetch_port=60061,
            ),
            cache_root=str(cache_root / "worker-a"),
        ),
        make_worker(
            config=WorkerRuntimeConfig(
                worker_id="worker-b",
                coordinator_addr=coordinator_addr,
                fetch_host="127.0.0.1",
                fetch_port=60062,
            ),
            cache_root=str(cache_root / "worker-b"),
        ),
    ]

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    trainer_1 = make_demo_trainer(
        coordinator_addr=coordinator_addr,
        job_id="demo-job-1",
    )
    trainer_2 = make_demo_trainer(
        coordinator_addr=coordinator_addr,
        job_id="demo-job-2",
    )

    t1 = threading.Thread(
        target=run_trainer_thread,
        args=(trainer_1, "demo-job-1"),
        daemon=True,
    )
    t2 = threading.Thread(
        target=run_trainer_thread,
        args=(trainer_2, "demo-job-2"),
        daemon=True,
    )

    try:
        t1.start()
        t2.start()

        t1.join()
        t2.join()

        for job in store.list_jobs():
            metrics = store.get_job_metrics(job.job_id)
            logger.info(
                "metrics job_id=%s get_next=%s reusable_hits=%s transient_hits=%s "
                "pending=%s materializations=%s last_commit_at_ms=%s",
                job.job_id,
                metrics.get_next_batch_calls,
                metrics.reusable_hits,
                metrics.transient_hits,
                metrics.pending_responses,
                metrics.materializations,
                metrics.last_commit_at_ms,
            )

    finally:
        for worker in workers:
            worker.stop()

        server.stop(0)


if __name__ == "__main__":
    main()