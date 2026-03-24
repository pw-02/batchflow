from __future__ import annotations

import logging
import tempfile
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.planner.batch_planner import RollingBatchPlanner, build_demo_manifest
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    logger = logging.getLogger("batchflow.demo")
    planner_addr = "127.0.0.1:50051"

    # -------------------------------------------------------------------------
    # Start planner
    # -------------------------------------------------------------------------

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(lookahead_default=16)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=4,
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
        num_shards=8,
        records_per_shard=16,
        source_prefix="memory://demo",
    )
    planner_service.register_dataset(manifest)

    server = serve_grpc(planner_service, host="127.0.0.1", port=50051)
    logger.info("planner gRPC server started at %s", planner_addr)

    # -------------------------------------------------------------------------
    # Start workers
    # -------------------------------------------------------------------------

    cache_root = Path(tempfile.gettempdir()) / "batchflow_torch_demo_cache"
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

    # -------------------------------------------------------------------------
    # PyTorch integration
    # -------------------------------------------------------------------------

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=planner_addr,
            job_id="torch-demo-job",
            dataset_id="demo-dataset",
            dataset_version="v1",
            pipeline_id="demo-pipeline",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=4,
            lookahead_batches=16,
            request_poll_interval_seconds=0.05,
            planner_timeout_seconds=5.0,
            fetch_timeout_seconds=5.0,
            prefetch_batches=4,
            queue_get_timeout_seconds=0.5,
        )
    )

    loader = DataLoader(
        dataset,
        batch_size=None,  # BatchFlow already yields complete batches
        num_workers=0,    # Keep this at 0; dataset now does background prefetch internally
    )

    model = TinyModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    # -------------------------------------------------------------------------
    # Tiny training loop
    # -------------------------------------------------------------------------

    try:
        model.train()

        for step, batch in enumerate(loader):
            x = torch.stack(
                [batch["x"].float(), batch["x2"].float()],
                dim=1,
            )
            y = batch["label"].long()

            logits = model(x)
            loss = criterion(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            logger.info(
                "step=%s batch_index=%s batch_size=%s loss=%.4f",
                step,
                batch["batch_index"],
                x.shape[0],
                float(loss.item()),
            )

            if step >= 9:
                break

    finally:
        for worker in workers:
            worker.stop()
        server.stop(0)


if __name__ == "__main__":
    main()