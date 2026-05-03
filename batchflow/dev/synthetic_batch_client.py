"""
Synthetic batch client for local development.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import grpc
from tqdm import tqdm

from batchflow.proto import batchflow_pb2
from batchflow.proto import batchflow_pb2_grpc


LOGGER = logging.getLogger("batchflow.dev.synthetic_batch_client")


@dataclass
class FetchedBatch:
    samples: list[dict[str, Any]]
    payload_bytes: int
    fetch_time_sec: float


@dataclass
class SyntheticBatchClientResult:
    job_id: str
    batches_completed: int
    samples_completed: int
    metrics: list[dict[str, Any]] = field(default_factory=list)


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
            self.channel = None
            self.stub = None

    def start_job(
        self,
        *,
        job_id: str,
        dataset_id: str,
        lookahead_batches: int,
    ) -> batchflow_pb2.StartJobResponse:
        assert self.stub is not None
        return self.stub.StartJob(
            batchflow_pb2.StartJobRequest(
                job_id=job_id,
                dataset_id=dataset_id,
                lookahead_batches=lookahead_batches,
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
        epoch: int,
        batch_index: int,
    ) -> batchflow_pb2.CommitBatchResponse:
        assert self.stub is not None
        return self.stub.CommitBatch(
            batchflow_pb2.CommitBatchRequest(
                job_id=job_id,
                batch_id=batch_id,
                epoch=epoch,
                batch_index=batch_index,
            )
        )

    def finish_job(
        self,
        *,
        job_id: str,
        reason: str,
        status: int,
    ) -> batchflow_pb2.FinishJobResponse:
        assert self.stub is not None
        return self.stub.FinishJob(
            batchflow_pb2.FinishJobRequest(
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


class SyntheticBatchClient:
    def __init__(
        self,
        *,
        coordinator_address: str = "127.0.0.1:50051",
        dataset_id: str = "synthetic-dataset",
        job_id: str | None = None,
        lookahead_batches: int = 16,
        request_poll_interval_seconds: float = 0.2,
        commit_delay_seconds: float = 0.01,
        show_progress: bool = True,
    ) -> None:
        self.coordinator_address = coordinator_address
        self.dataset_id = dataset_id
        self.job_id = job_id or f"job-{uuid.uuid4().hex[:8]}"
        self.lookahead_batches = lookahead_batches
        self.request_poll_interval_seconds = request_poll_interval_seconds
        self.commit_delay_seconds = commit_delay_seconds
        self.show_progress = show_progress

        self.coordinator_client = CoordinatorGrpcClient(coordinator_address)
        self.worker_fetch_client = WorkerFetchClient()

        self._opened_job_id: str | None = None

    def start(self) -> None:
        self.coordinator_client.connect()

        resp = self.coordinator_client.start_job(
            job_id=self.job_id,
            dataset_id=self.dataset_id,
            lookahead_batches=self.lookahead_batches,
        )

        self._opened_job_id = resp.job_id
        self.job_id = resp.job_id

        LOGGER.info(
            "Synthetic batch client started job_id=%s epoch=%s next_batch_index=%s",
            resp.job_id,
            resp.epoch,
            resp.next_batch_index,
        )

    def stop(
        self,
        *,
        finish_job: bool = True,
        reason: str = "synthetic batch client stopped",
        status: int = batchflow_pb2.JOB_STATUS_CANCELLED,
    ) -> None:
        try:
            if finish_job and self._opened_job_id:
                self.coordinator_client.finish_job(
                    job_id=self._opened_job_id,
                    reason=reason,
                    status=status,
                )
        finally:
            self.coordinator_client.close()
            self.worker_fetch_client.close()

    def run(
        self,
        *,
        max_batches: int | None = None,
    ) -> SyntheticBatchClientResult:
        self.start()

        completed_normally = False
        batches_completed = 0
        samples_completed = 0
        metrics: list[dict[str, Any]] = []

        pending_polls_before_batch = 0
        coordinator_wait_start = time.perf_counter()
        run_start = time.perf_counter()

        wait_total_sec = 0.0
        fetch_total_sec = 0.0
        commit_total_sec = 0.0
        batch_latency_total_sec = 0.0

        progress_bar = None
        if self.show_progress:
            progress_bar = tqdm(
                total=max_batches,
                desc=f"{self.job_id}",
                unit="batch",
                dynamic_ncols=True,
                leave=True,
            )

        try:
            while True:
                get_next_start = time.perf_counter()
                resp = self.coordinator_client.get_next_batch(self.job_id)
                get_next_time_sec = time.perf_counter() - get_next_start

                handle = resp.batch_handle

                if resp.done:
                    LOGGER.info("Synthetic batch client finished job_id=%s", self.job_id)
                    completed_normally = True
                    break

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_PENDING:
                    pending_polls_before_batch += 1
                    time.sleep(self.request_poll_interval_seconds)
                    continue

                if handle.delivery_mode in (
                    batchflow_pb2.DELIVERY_MODE_CACHE,
                    batchflow_pb2.DELIVERY_MODE_WORKER,
                ):
                    batch_received_at = time.perf_counter()
                    coordinator_wait_time_sec = batch_received_at - coordinator_wait_start

                    epoch = int(resp.epoch)
                    batch_index = resp.batch_index if resp.has_batch_index else -1
                    delivery_mode = _delivery_mode_name(handle.delivery_mode)

                    fetched = self._fetch_batch_via_worker(handle)

                    if self.commit_delay_seconds > 0:
                        time.sleep(self.commit_delay_seconds)

                    sample_ids = [sample.get("sample_id", "") for sample in fetched.samples]

                    commit_start = time.perf_counter()
                    self.coordinator_client.commit_batch(
                        job_id=self.job_id,
                        batch_id=handle.batch_id,
                        epoch=epoch,
                        batch_index=batch_index,
                    )
                    commit_time_sec = time.perf_counter() - commit_start

                    batches_completed += 1
                    samples_completed += len(fetched.samples)

                    batch_done_at = time.perf_counter()
                    batch_latency_sec = batch_done_at - batch_received_at
                    elapsed_sec = batch_done_at - run_start

                    wait_total_sec += coordinator_wait_time_sec
                    fetch_total_sec += fetched.fetch_time_sec
                    commit_total_sec += commit_time_sec
                    batch_latency_total_sec += batch_latency_sec

                    avg_wait_sec = wait_total_sec / batches_completed
                    avg_fetch_sec = fetch_total_sec / batches_completed
                    avg_commit_sec = commit_total_sec / batches_completed
                    avg_batch_latency_sec = batch_latency_total_sec / batches_completed
                    batches_per_sec = batches_completed / max(elapsed_sec, 1e-9)
                    samples_per_sec = samples_completed / max(elapsed_sec, 1e-9)

                    metrics.append(
                        {
                            "timestamp_unix": time.time(),
                            "job_id": self.job_id,
                            "dataset_id": self.dataset_id,
                            "batch_id": handle.batch_id,
                            "epoch": epoch,
                            "batch_index": batch_index,
                            "delivery_mode": delivery_mode,
                            "sample_ids": sample_ids,
                            "sample_count": len(fetched.samples),
                            "payload_bytes": fetched.payload_bytes,
                            "get_next_batch_time_sec": get_next_time_sec,
                            "coordinator_wait_time_sec": coordinator_wait_time_sec,
                            "pending_polls_before_batch": pending_polls_before_batch,
                            "fetch_time_sec": fetched.fetch_time_sec,
                            "commit_time_sec": commit_time_sec,
                            "batch_latency_sec": batch_latency_sec,
                            "elapsed_sec": elapsed_sec,
                            "avg_wait_sec": avg_wait_sec,
                            "avg_fetch_sec": avg_fetch_sec,
                            "avg_commit_sec": avg_commit_sec,
                            "avg_batch_latency_sec": avg_batch_latency_sec,
                            "batches_per_sec": batches_per_sec,
                            "samples_per_sec": samples_per_sec,
                            "batches_completed": batches_completed,
                            "samples_completed": samples_completed,
                        }
                    )

                    if progress_bar is not None:
                        progress_bar.update(1)
                        progress_bar.set_postfix(
                            {
                                "mode": delivery_mode,
                                "epoch": epoch,
                                "idx": batch_index,
                                "samples": samples_completed,
                                "wait": f"{avg_wait_sec:.3f}s",
                                "fetch": f"{avg_fetch_sec:.3f}s",
                                "commit": f"{avg_commit_sec:.3f}s",
                                "lat": f"{avg_batch_latency_sec:.3f}s",
                                "b/s": f"{batches_per_sec:.2f}",
                            }
                        )

                    if max_batches is not None and batches_completed >= max_batches:
                        LOGGER.info(
                            "Synthetic batch client reached max_batches=%s job_id=%s",
                            max_batches,
                            self.job_id,
                        )
                        completed_normally = True
                        break

                    pending_polls_before_batch = 0
                    coordinator_wait_start = time.perf_counter()
                    continue

                if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_FAILED:
                    raise RuntimeError(f"Coordinator returned failed batch handle: {handle}")

                raise RuntimeError(f"Unexpected delivery mode={handle.delivery_mode}")

            return SyntheticBatchClientResult(
                job_id=self.job_id,
                batches_completed=batches_completed,
                samples_completed=samples_completed,
                metrics=metrics,
            )

        finally:
            if progress_bar is not None:
                progress_bar.close()

            if completed_normally:
                self.stop(
                    finish_job=True,
                    reason="synthetic batch client completed job",
                    status=batchflow_pb2.JOB_STATUS_COMPLETED,
                )
            else:
                self.stop(
                    finish_job=True,
                    reason="synthetic batch client interrupted",
                    status=batchflow_pb2.JOB_STATUS_CANCELLED,
                )

    def run_until_done(self) -> None:
        self.run()

    def _fetch_batch_via_worker(
        self,
        handle: batchflow_pb2.BatchHandle,
    ) -> FetchedBatch:
        metadata = {kv.key: kv.value for kv in handle.metadata}

        host = metadata.get("fetch_host")
        port = metadata.get("fetch_port")
        key = metadata.get("fetch_key")

        if not host or not port or not key:
            raise RuntimeError(f"Missing worker fetch metadata in handle: {metadata}")

        if handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_CACHE:
            storage_class = batchflow_pb2.STORAGE_CLASS_REUSABLE
        elif handle.delivery_mode == batchflow_pb2.DELIVERY_MODE_WORKER:
            storage_class = batchflow_pb2.STORAGE_CLASS_TRANSIENT
        else:
            raise RuntimeError(
                f"Invalid delivery mode for fetch: {handle.delivery_mode}"
            )

        fetch_start = time.perf_counter()
        payload = self.worker_fetch_client.fetch_batch(
            host=host,
            port=int(port),
            key=key,
            storage_class=storage_class,
        )
        fetch_time_sec = time.perf_counter() - fetch_start

        samples = json.loads(payload.decode("utf-8"))

        if not isinstance(samples, list):
            raise RuntimeError(
                f"Expected synthetic payload to decode to list, got {type(samples)}"
            )

        return FetchedBatch(
            samples=samples,
            payload_bytes=len(payload),
            fetch_time_sec=fetch_time_sec,
        )


def _delivery_mode_name(value: int) -> str:
    mapping = {
        batchflow_pb2.DELIVERY_MODE_CACHE: "cache",
        batchflow_pb2.DELIVERY_MODE_WORKER: "worker",
        batchflow_pb2.DELIVERY_MODE_PENDING: "pending",
        batchflow_pb2.DELIVERY_MODE_FAILED: "failed",
    }

    return mapping.get(value, f"unknown({value})")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    client = SyntheticBatchClient()
    result = client.run(max_batches=10)

    LOGGER.info(
        "Synthetic batch client result job_id=%s batches=%s samples=%s",
        result.job_id,
        result.batches_completed,
        result.samples_completed,
    )