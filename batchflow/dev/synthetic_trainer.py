"""
Synthetic trainer for local development.

This is not a production trainer. It is a small reference client that:
- opens a job
- polls for batches
- fetches batches from workers
- commits batches back to the coordinator
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import grpc

from batchflow.proto import batchflow_pb2
from batchflow.proto import batchflow_pb2_grpc


LOGGER = logging.getLogger("batchflow.dev.synthetic_trainer")


@dataclass
class SyntheticTrainerResult:
    job_id: str
    batches_completed: int
    rows_completed: int
    metrics_rows: list[dict[str, Any]] = field(default_factory=list)


class CoordinatorGrpcClient:
    def __init__(self, coordinator_address: str) -> None:
        self.coordinator_address = coordinator_address
        self.channel: grpc.Channel | None = None
        self.stub: batchflow_pb2_grpc.CoordinatorServiceStub | None = None

    def connect(self) -> None:
        self.channel = grpc.insecure_channel(
            self.coordinator_address,
            options=[
                ("grpc.max_send_message_length", 64 * 1024 * 1024),
                ("grpc.max_receive_message_length", 64 * 1024 * 1024),
            ],
        )
        self.stub = batchflow_pb2_grpc.CoordinatorServiceStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()

    def open_job(
        self,
        request: batchflow_pb2.OpenJobRequest,
    ) -> batchflow_pb2.OpenJobResponse:
        assert self.stub is not None
        return self.stub.OpenJob(request)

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
        status: int,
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
    ) -> bytes:
        addr = f"{host}:{port}"
        stub = self._get_stub(addr)

        resp = stub.FetchBatch(
            batchflow_pb2.FetchBatchRequest(
                key=key,
                storage_class=storage_class,
            )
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


class SyntheticTrainerClient:
    def __init__(
        self,
        *,
        coordinator_address: str,
        dataset_id: str = "synthetic-dataset",
        job_id: str | None = None,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        batch_size: int = 4,
        drop_last: bool = False,
        shuffle: bool = True,
        seed: int = 123,
        lookahead_batches: int = 16,
        request_poll_interval_seconds: float = 0.2,
        commit_delay_seconds: float = 0.01,
    ) -> None:
        self.coordinator_address = coordinator_address
        self.dataset_id = dataset_id
        self.job_id = job_id or f"job-{uuid.uuid4().hex[:8]}"

        self.epoch = epoch
        self.rank = rank
        self.world_size = world_size
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.shuffle = shuffle
        self.seed = seed
        self.lookahead_batches = lookahead_batches

        self.request_poll_interval_seconds = request_poll_interval_seconds
        self.commit_delay_seconds = commit_delay_seconds

        self.coordinator_client = CoordinatorGrpcClient(coordinator_address)
        self.worker_fetch_client = WorkerFetchClient()

        self._opened_job_id: str | None = None

    def start(self) -> None:
        self.coordinator_client.connect()

        resp = self.coordinator_client.open_job(
            batchflow_pb2.OpenJobRequest(
                job_id=self.job_id,
                dataset_id=self.dataset_id,
                epoch=self.epoch,
                rank=self.rank,
                world_size=self.world_size,
                batch_size=self.batch_size,
                drop_last=self.drop_last,
                shuffle=self.shuffle,
                seed=self.seed,
                lookahead_batches=self.lookahead_batches,
            )
        )

        self._opened_job_id = resp.job_id
        self.job_id = resp.job_id

        LOGGER.info(
            "Synthetic trainer opened job job_id=%s next_batch_index=%s",
            resp.job_id,
            resp.next_batch_index,
        )

    def stop(
        self,
        *,
        close_job: bool = True,
        reason: str = "synthetic trainer stopped",
        status: int = batchflow_pb2.JOB_STATUS_CANCELLED,
    ) -> None:
        try:
            if close_job and self._opened_job_id:
                self.coordinator_client.close_job(
                    job_id=self._opened_job_id,
                    reason=reason,
                    status=status,
                )
        finally:
            self.coordinator_client.close()
            self.worker_fetch_client.close()

    def run(self) -> SyntheticTrainerResult:
        self.start()

        completed_normally = False
        batches_completed = 0
        rows_completed = 0
        metrics_rows: list[dict[str, Any]] = []

        try:
            while True:
                resp = self.coordinator_client.get_next_batch(self.job_id)
                handle = resp.batch_handle

                if resp.done:
                    LOGGER.info("Synthetic trainer finished job_id=%s", self.job_id)
                    completed_normally = True
                    break

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
                    time.sleep(self.request_poll_interval_seconds)
                    continue

                if handle.delivery_mode in (
                    batchflow_pb2.DELIVERY_MODE_CACHE,
                    batchflow_pb2.DELIVERY_MODE_TRANSIENT,
                ):
                    rows = self._fetch_rows_via_worker(handle)
                    batch_index = resp.batch_index if resp.has_batch_index else -1

                    LOGGER.info(
                        "Synthetic trainer received job_id=%s batch_id=%s "
                        "batch_index=%s mode=%s rows=%s",
                        self.job_id,
                        handle.batch_id,
                        batch_index,
                        _delivery_mode_name(handle.delivery_mode),
                        len(rows),
                    )

                    if rows:
                        LOGGER.info("Synthetic trainer preview first_row=%s", rows[0])

                    time.sleep(self.commit_delay_seconds)

                    self.coordinator_client.commit_batch(
                        job_id=self.job_id,
                        batch_id=handle.batch_id,
                        batch_index=batch_index,
                    )

                    batches_completed += 1
                    rows_completed += len(rows)

                    metrics_rows.append(
                        {
                            "timestamp_unix": time.time(),
                            "job_id": self.job_id,
                            "dataset_id": self.dataset_id,
                            "batch_id": handle.batch_id,
                            "batch_index": batch_index,
                            "delivery_mode": _delivery_mode_name(
                                handle.delivery_mode
                            ),
                            "rows": len(rows),
                            "batches_completed": batches_completed,
                            "rows_completed": rows_completed,
                        }
                    )

                    continue

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_FAILED:
                    raise RuntimeError(
                        f"Coordinator returned failed batch handle: {handle}"
                    )

                raise RuntimeError(f"Unexpected delivery mode={handle.delivery_mode}")

            return SyntheticTrainerResult(
                job_id=self.job_id,
                batches_completed=batches_completed,
                rows_completed=rows_completed,
                metrics_rows=metrics_rows,
            )

        finally:
            if completed_normally:
                self.stop(
                    close_job=True,
                    reason="synthetic trainer completed job",
                    status=batchflow_pb2.JOB_STATUS_COMPLETED,
                )
            else:
                self.stop(
                    close_job=True,
                    reason="synthetic trainer interrupted",
                    status=batchflow_pb2.JOB_STATUS_CANCELLED,
                )

    def run_until_done(self) -> None:
        self.run()

    def _fetch_rows_via_worker(
        self,
        handle: batchflow_pb2.BatchHandle,
    ) -> list[dict[str, Any]]:
        metadata = {kv.key: kv.value for kv in handle.metadata}

        host = metadata.get("fetch_host")
        port = metadata.get("fetch_port")
        key = metadata.get("fetch_key")

        if not host or not port or not key:
            raise RuntimeError(f"Missing worker fetch metadata in handle: {metadata}")

        if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_CACHE:
            storage_class = batchflow_pb2.STORAGE_CLASS_REUSABLE
        elif handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_TRANSIENT:
            storage_class = batchflow_pb2.STORAGE_CLASS_TRANSIENT
        else:
            raise RuntimeError(
                f"Invalid delivery mode for fetch: {handle.delivery_mode}"
            )

        payload = self.worker_fetch_client.fetch_batch(
            host=host,
            port=int(port),
            key=key,
            storage_class=storage_class,
        )

        return json.loads(payload.decode("utf-8"))


def _delivery_mode_name(value: int) -> str:
    mapping = {
        batchflow_pb2.DELIVERY_MODE_CACHE: "cache",
        batchflow_pb2.DELIVERY_MODE_TRANSIENT: "transient",
        batchflow_pb2.DELIVERY_MODE_PENDING: "pending",
        batchflow_pb2.DELIVERY_MODE_FAILED: "failed",
    }

    return mapping.get(value, f"unknown({value})")


if __name__ == "__main__":
   client = SyntheticTrainerClient()