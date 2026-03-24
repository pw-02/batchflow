from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

import grpc
import torch
from torch.utils.data import IterableDataset

from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc

LOGGER = logging.getLogger("batchflow.trainer.pytorch")


@dataclass
class BatchFlowTorchConfig:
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
    fetch_timeout_seconds: Optional[float] = None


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

    def open_job(self, config: BatchFlowTorchConfig) -> batchflow_pb2.OpenJobResponse:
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

    def close_job(
        self,
        *,
        job_id: str,
        reason: str,
        status: int = batchflow_pb2.JOB_STATUS_CANCELLED,
    ) -> batchflow_pb2.CloseJobResponse:
        assert self.stub is not None
        return self.stub.CloseJob(
            batchflow_pb2.CloseJobRequest(
                job_id=job_id,
                reason=reason,
                status=status,
            )
        )


class WorkerFetchClient:
    def __init__(self) -> None:
        self._channels: dict[str, grpc.Channel] = {}
        self._stubs: dict[str, batchflow_pb2_grpc.WorkerDataServiceStub] = {}

    def fetch_batch(
        self,
        *,
        host: str,
        port: int,
        key: str,
        storage_class: int,
        timeout_seconds: Optional[float] = None,
    ) -> bytes:
        addr = f"{host}:{port}"
        stub = self._get_stub(addr)

        resp = stub.FetchBatch(
            batchflow_pb2.FetchBatchRequest(
                key=key,
                storage_class=storage_class,
            ),
            timeout=timeout_seconds,
        )
        return resp.payload

    def close(self) -> None:
        for channel in self._channels.values():
            channel.close()
        self._channels.clear()
        self._stubs.clear()

    def _get_stub(self, addr: str) -> batchflow_pb2_grpc.WorkerDataServiceStub:
        if addr not in self._stubs:
            channel = grpc.insecure_channel(
                addr,
                options=[
                    ("grpc.max_send_message_length", 64 * 1024 * 1024),
                    ("grpc.max_receive_message_length", 64 * 1024 * 1024),
                ],
            )
            self._channels[addr] = channel
            self._stubs[addr] = batchflow_pb2_grpc.WorkerDataServiceStub(channel)
        return self._stubs[addr]


def tensorize_rows(rows: list[dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "x": torch.empty(0, dtype=torch.long),
            "x2": torch.empty(0, dtype=torch.long),
            "label": torch.empty(0, dtype=torch.long),
            "sample_id": [],
        }

    x = torch.tensor([int(r["x"]) for r in rows], dtype=torch.long)
    x2 = torch.tensor([int(r["x2"]) for r in rows], dtype=torch.long)
    label = torch.tensor([int(r["label"]) for r in rows], dtype=torch.long)

    return {
        "x": x,
        "x2": x2,
        "label": label,
        "sample_id": [str(r["sample_id"]) for r in rows],
        "batch_id": str(rows[0].get("batch_id", "")),
        "batch_index": int(rows[0].get("batch_index", -1)),
        "job_id": str(rows[0].get("job_id", "")),
        "epoch": int(rows[0].get("epoch", 0)),
        "rank": int(rows[0].get("rank", 0)),
    }


class BatchFlowIterableDataset(IterableDataset):
    def __init__(self, config: BatchFlowTorchConfig) -> None:
        super().__init__()
        self.config = config

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        planner_client = PlannerGrpcClient(self.config.planner_addr)
        worker_fetch_client = WorkerFetchClient()
        job_id: Optional[str] = None
        completed_normally = False

        try:
            planner_client.connect()

            job_id = self.config.job_id or f"torch-job-{uuid.uuid4().hex[:8]}"
            cfg = BatchFlowTorchConfig(**{**self.config.__dict__, "job_id": job_id})

            resp = planner_client.open_job(cfg)
            LOGGER.info(
                "opened BatchFlow torch job job_id=%s next_batch_index=%s",
                resp.job_id,
                resp.next_batch_index,
            )

            while True:
                next_resp = planner_client.get_next_batch(job_id)

                if next_resp.done:
                    LOGGER.info("BatchFlow dataset done job_id=%s", job_id)
                    completed_normally = True
                    break

                handle = next_resp.batch_handle

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
                    time.sleep(cfg.request_poll_interval_seconds)
                    continue

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_FAILED:
                    raise RuntimeError(f"planner returned failed batch handle: {handle}")

                if handle.delivery_mode not in (
                    batchflow_pb2.DELIVERY_MODE_CACHE,
                    batchflow_pb2.DELIVERY_MODE_TRANSIENT,
                ):
                    raise RuntimeError(f"unexpected delivery mode={handle.delivery_mode}")

                metadata = {kv.key: kv.value for kv in handle.metadata}
                host = metadata.get("fetch_host")
                port = metadata.get("fetch_port")
                key = metadata.get("fetch_key")

                if not host or not port or not key:
                    raise RuntimeError(f"missing worker fetch metadata: {metadata}")

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_CACHE:
                    storage_class = batchflow_pb2.STORAGE_CLASS_REUSABLE
                else:
                    storage_class = batchflow_pb2.STORAGE_CLASS_TRANSIENT

                payload = worker_fetch_client.fetch_batch(
                    host=host,
                    port=int(port),
                    key=key,
                    storage_class=storage_class,
                    timeout_seconds=cfg.fetch_timeout_seconds,
                )
                rows = json.loads(payload.decode("utf-8"))
                batch = tensorize_rows(rows)

                batch_index = next_resp.batch_index if next_resp.has_batch_index else -1

                planner_client.commit_batch(
                    job_id=job_id,
                    batch_id=handle.batch_id,
                    batch_index=batch_index,
                )

                yield batch

        finally:
            try:
                if job_id:
                    planner_client.close_job(
                        job_id=job_id,
                        reason="torch iterable dataset closed" if not completed_normally else "torch job completed",
                        status=batchflow_pb2.JOB_STATUS_CANCELLED if not completed_normally else batchflow_pb2.JOB_STATUS_COMPLETED,
                    )
            finally:
                worker_fetch_client.close()
                planner_client.close()