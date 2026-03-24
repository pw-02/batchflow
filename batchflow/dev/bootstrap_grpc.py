from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.manifest_builder import build_demo_manifest
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=10.0,
        )
    )
    planner_service = PlannerService(
        store=store,
        batch_planner=batch_planner,
        scheduler=scheduler,
    )

    manifest = build_demo_manifest(
        dataset_id="demo-dataset",
        dataset_version="v1",
        num_shards=6,
        records_per_shard=12,
        source_prefix="memory://demo",
    )
    planner_service.register_dataset(manifest)

    server = serve_grpc(planner_service, host="127.0.0.1", port=50051)
    logging.getLogger("batchflow.dev").info("planner gRPC server started at 127.0.0.1:50051")

    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop(0)


if __name__ == "__main__":
    main()