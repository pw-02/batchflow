"""
Local development harness for BatchFlow.

- Spins up coordinator + workers
- Runs a demo trainer job
"""

from __future__ import annotations

import logging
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


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    coordinator_addr = "127.0.0.1:50051"

    store = CoordinatorStore()
    batch_coordinator = BatchCoordinator(default_lookahead=16)

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            candidate_window_size=8,
            reuse_threshold=10.0,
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
        num_shards=1,
        records_per_shard=100,
        source_prefix="memory://demo",
    )
    coordinator_service.register_dataset(manifest)

    server = serve_grpc(
        coordinator_service,
        host="127.0.0.1",
        port=50051,
    )

    logging.getLogger("batchflow.dev").info(
        "coordinator gRPC server started at %s",
        coordinator_addr,
    )

    cache_root = Path("tmp/batchflow_dev_cache_grpc")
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

    trainer = make_demo_trainer(
        coordinator_addr=coordinator_addr,
        job_id="demo-job-1",
    )

    try:
        trainer.run_until_done()
    finally:
        for worker in workers:
            worker.stop()
        server.stop(0)


if __name__ == "__main__":
    main()