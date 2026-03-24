from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import grpc

from batchflow.cache.local_store import LocalCacheStore
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc

LOGGER = logging.getLogger("batchflow.trainer.grpc")


@dataclass
class TrainerConfig:
    planner_addr: str = "127.0.0.1:50051"

    job_id: str = ""
    dataset_id: str = "demo-dataset"
    dataset_version: str = "v1"
    pipeline_id: str = "demo-pipeline"
    pipeline_version: str = "v1"

    epoch: int = 0
    rank: int = 0
    world_size: int = 1
    batch_size: int = 4
    drop_last: bool = False
    shuffle: bool = True
    seed: int = 123
    lookahead_batches: int = 16

    request_poll_interval_seconds: float = 0.2
    commit_delay_seconds: float = 0.01


class PlannerGrpcClient:
    def __init__(self, planner_addr: str) -> None:
        self.planner_addr = planner_addr
        self.channel: Optional[grpc.Channel] = None
        self.stub: Optional[batchflow_pb2_grpc.PlannerServiceStub] = None

    def connect(self) -> None:
        self.channel = grpc.insecure_channel(
            self.planner_addr,
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.PlannerServiceStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()

    def open_job(self, config: TrainerConfig) -> batchflow_pb2.OpenJobResponse:
        assert self.stub is not None
        return self.stub.OpenJob(
            batchflow_pb2.OpenJobRequest(
                job_id=config.job_id,
                dataset_id=config.dataset_id,
                dataset_version=config.dataset_version,
                pipeline_id=config.pipeline_id,
                pipeline_version=config.pipeline_version,
                epoch=config.epoch,
                rank=config.rank,
                world_size=config.world_size,
                batch_size=config.batch_size,
                drop_last=config.drop_last,
                shuffle=config.shuffle,
                seed=config.seed,
                lookahead_batches=config.lookahead_batches,
            )
        )

    def get_next_batch(self, job_id: str) -> batchflow_pb2.GetNextBatchResponse:
        assert self.stub is not None
        return self.stub.GetNextBatch(
            batchflow_pb2.GetNextBatchRequest(job_id=job_id)
        )

    def commit_batch(
        self,
        *,
        job_id: str,
        batch_id: str,
        batch_index: int,
    ) -> batchflow_pb2.CommitBatchResponse:
        assert self.stub is not None
        return self.stub.CommitBatch(
            batchflow_pb2.CommitBatchRequest(
                job_id=job_id,
                batch_id=batch_id,
                batch_index=batch_index,
            )
        )


class TrainerClient:
    """
    gRPC trainer client for planner-centric BatchFlow.

    Flow:
      - OpenJob over gRPC
      - repeatedly GetNextBatch over gRPC
      - fetch payload from storage path
      - CommitBatch over gRPC
    """

    def __init__(
        self,
        *,
        config: TrainerConfig,
        planner_client: PlannerGrpcClient,
        cache_store: LocalCacheStore,
    ) -> None:
        self.config = config
        self.planner_client = planner_client
        self.cache_store = cache_store

    def start(self) -> None:
        self.planner_client.connect()
        if not self.config.job_id:
            self.config.job_id = f"job-{uuid.uuid4().hex[:8]}"

        resp = self.planner_client.open_job(self.config)
        LOGGER.info(
            "trainer opened job job_id=%s next_batch_index=%s",
            resp.job_id,
            resp.next_batch_index,
        )

    def stop(self) -> None:
        self.planner_client.close()

    def run_until_done(self) -> None:
        self.start()
        try:
            while True:
                resp = self.planner_client.get_next_batch(self.config.job_id)
                handle = resp.batch_handle

                if resp.done:
                    LOGGER.info("trainer finished job_id=%s", self.config.job_id)
                    break

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
                    time.sleep(self.config.request_poll_interval_seconds)
                    continue

                if handle.delivery_mode in (
                    batchflow_pb2.DELIVERY_MODE_CACHE,
                    batchflow_pb2.DELIVERY_MODE_TRANSIENT,
                ):
                    rows = self._fetch_rows(handle.location)

                    batch_index = resp.batch_index if resp.has_batch_index else -1
                    LOGGER.info(
                        "trainer received job_id=%s batch_id=%s batch_index=%s mode=%s rows=%s",
                        self.config.job_id,
                        handle.batch_id,
                        batch_index,
                        _delivery_mode_name(handle.delivery_mode),
                        len(rows),
                    )

                    if rows:
                        LOGGER.info("trainer preview first_row=%s", rows[0])

                    time.sleep(self.config.commit_delay_seconds)

                    self.planner_client.commit_batch(
                        job_id=self.config.job_id,
                        batch_id=handle.batch_id,
                        batch_index=batch_index,
                    )
                    continue

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_FAILED:
                    raise RuntimeError(f"planner returned failed batch handle: {handle}")

                raise RuntimeError(f"unexpected delivery mode={handle.delivery_mode}")
        finally:
            self.stop()

    def _fetch_rows(self, location: str) -> list[dict[str, Any]]:
        payload = self.cache_store.get_bytes(location)
        return json.loads(payload.decode("utf-8"))


def _delivery_mode_name(value: int) -> str:
    mapping = {
        batchflow_pb2.DELIVERY_MODE_CACHE: "cache",
        batchflow_pb2.DELIVERY_MODE_TRANSIENT: "transient",
        batchflow_pb2.DELIVERY_MODE_PENDING: "pending",
        batchflow_pb2.DELIVERY_MODE_FAILED: "failed",
    }
    return mapping.get(value, f"unknown({value})")


def make_default_trainer(
    *,
    planner_addr: str,
    cache_root: str,
    job_id: Optional[str] = None,
) -> TrainerClient:
    cache_store = LocalCacheStore(
        root_dir=cache_root,
        worker_id="shared-local-store",
    )
    config = TrainerConfig(
        planner_addr=planner_addr,
        job_id=job_id or f"job-{uuid.uuid4().hex[:8]}",
    )
    planner_client = PlannerGrpcClient(planner_addr=planner_addr)

    return TrainerClient(
        config=config,
        planner_client=planner_client,
        cache_store=cache_store,
    )