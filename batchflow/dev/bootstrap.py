from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import coordinatorService
from batchflow.coordinator.store import coordinatorStore
from batchflow.trainer.client import make_default_trainer
from batchflow.worker.runtime import make_default_worker


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    # -------------------------------------------------------------------------
    # Shared coordinator state
    # -------------------------------------------------------------------------

    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=10.0,  # high for demo so most batches become transient
        )
    )
    coordinator_service = coordinatorService(
        store=store,
        batch_coordinator=batch_coordinator,
        scheduler=scheduler,
    )

    # -------------------------------------------------------------------------
    # Register demo dataset
    # -------------------------------------------------------------------------

    manifest = build_demo_manifest(
        dataset_id="demo-dataset",
        dataset_version="v1",
        num_shards=6,
        records_per_shard=12,
        source_prefix="memory://demo",
    )
    coordinator_service.register_dataset(manifest)

    # -------------------------------------------------------------------------
    # Shared local cache root
    # -------------------------------------------------------------------------

    cache_root = Path(tempfile.gettempdir()) / "batchflow_dev_cache"
    cache_root = Path("C:/Users/pw/projects/BatchFlow/tmp") / "batchflow_dev_cache"
    cache_root.mkdir(parents=True, exist_ok=True)

    logging.getLogger("batchflow.dev").info("using cache root %s", cache_root)

    # -------------------------------------------------------------------------
    # Start workers
    # -------------------------------------------------------------------------

    workers = [
        make_default_worker(coordinator_service=coordinator_service, cache_root=str(cache_root), worker_id="worker-a"),
        make_default_worker(coordinator_service=coordinator_service, cache_root=str(cache_root), worker_id="worker-b"),
    ]

    for worker in workers:
        worker.start()

    # Give workers a moment to register.
    time.sleep(0.5)

    # -------------------------------------------------------------------------
    # Start trainer
    # -------------------------------------------------------------------------

    trainer = make_default_trainer(
        coordinator_service=coordinator_service,
        cache_root=str(cache_root),
        job_id="demo-job-1",
    )

    try:
        trainer.run_until_done()
    finally:
        for worker in workers:
            worker.stop()


if __name__ == "__main__":
    main()