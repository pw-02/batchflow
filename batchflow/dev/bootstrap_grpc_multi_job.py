from __future__ import annotations

import logging
import tempfile
import threading
import time
from pathlib import Path

from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import coordinatorService
from batchflow.coordinator.store import coordinatorStore
from batchflow.trainer.grpc_client import make_default_trainer
from batchflow.worker.grpc_runtime import make_default_worker


def run_trainer_thread(trainer, name: str) -> None:
    try:
        logging.getLogger("batchflow.dev").info("starting trainer %s", name)
        trainer.run_until_done()
        logging.getLogger("batchflow.dev").info("trainer %s finished", name)
    except Exception:
        logging.getLogger("batchflow.dev").exception("trainer %s failed", name)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    coordinator_addr = "127.0.0.1:50051"

    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,   # lower threshold so reuse/cache behavior appears
            reusable_cost_threshold=8.0,
            ready_ahead_target=4,
        )
    )
    coordinator_service = coordinatorService(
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

    server = serve_grpc(coordinator_service, host="127.0.0.1", port=50051)
    logging.getLogger("batchflow.dev").info("coordinator gRPC server started at %s", coordinator_addr)

    cache_root = Path(tempfile.gettempdir()) / "batchflow_dev_cache_grpc_multi"
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = [
        make_default_worker(
            coordinator_addr=coordinator_addr,
            cache_root=str(cache_root),
            worker_id="worker-a",
            fetch_host="127.0.0.1",
            fetch_port=60061,
        ),
        make_default_worker(
            coordinator_addr=coordinator_addr,
            cache_root=str(cache_root),
            worker_id="worker-b",
            fetch_host="127.0.0.1",
            fetch_port=60062,
        ),
    ]

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    trainer_1 = make_default_trainer(
        coordinator_addr=coordinator_addr,
        job_id="demo-job-1",
    )
    trainer_2 = make_default_trainer(
        coordinator_addr=coordinator_addr,
        job_id="demo-job-2",
    )

    t1 = threading.Thread(target=run_trainer_thread, args=(trainer_1, "job-1"), daemon=True)
    t2 = threading.Thread(target=run_trainer_thread, args=(trainer_2, "job-2"), daemon=True)

    try:
        t1.start()
        t2.start()

        t1.join()
        t2.join()

        # Print simple metrics summary from coordinator store.
        logger = logging.getLogger("batchflow.dev")
        for job in store.list_jobs():
            metrics = store.get_job_metrics(job.job_id)
            logger.info(
                "metrics job_id=%s get_next=%s reusable_hits=%s transient_hits=%s pending=%s materializations=%s last_commit_at_ms=%s",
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