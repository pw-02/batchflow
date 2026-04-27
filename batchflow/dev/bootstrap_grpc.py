from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_demo_manifest
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import coordinatorService
from batchflow.coordinator.store import coordinatorStore


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=10.0,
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
        num_shards=6,
        records_per_shard=12,
        source_prefix="memory://demo",
    )
    coordinator_service.register_dataset(manifest)

    server = serve_grpc(coordinator_service, host="127.0.0.1", port=50051)
    logging.getLogger("batchflow.dev").info("coordinator gRPC server started at 127.0.0.1:50051")

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    main()