from __future__ import annotations

import logging
import time
from pathlib import Path

from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.manifest_builder import build_demo_manifest
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.grpc_client import make_default_trainer
from batchflow.worker.grpc_runtime import make_default_worker



def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    planner_addr = "127.0.0.1:50051"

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
    logging.getLogger("batchflow.dev").info("planner gRPC server started at %s", planner_addr)

    # cache_root = Path(tempfile.gettempdir()) / "batchflow_dev_cache_grpc"
    cache_root = Path("tmp/batchflow_dev_cache_grpc") 
    cache_root.mkdir(parents=True, exist_ok=True)

    workers = [
        make_default_worker(
            planner_addr=planner_addr,
            cache_root=str(cache_root),
            worker_id="worker-a",
            fetch_host="127.0.0.1",
            fetch_port=60061,
        ),
        make_default_worker(
            planner_addr=planner_addr,
            cache_root=str(cache_root),
            worker_id="worker-b",
            fetch_host="127.0.0.1",
            fetch_port=60062,
        ),
    ]

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    trainer = make_default_trainer(
        planner_addr=planner_addr,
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