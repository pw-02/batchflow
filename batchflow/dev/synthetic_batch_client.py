"""
Synthetic batch client for local development.

This client expects synthetic payloads encoded as PayloadFormat.JSON_RECORDS.
It is intentionally not a PyTorch client.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from tqdm import tqdm

from batchflow.clients.coordinator_client import CoordinatorGrpcClient
from batchflow.clients.worker_client import WorkerFetchClient
from batchflow.common.payload_formats import PayloadFormat
from batchflow.proto import batchflow_pb2


LOGGER = logging.getLogger("batchflow.dev.synthetic_batch_client")


@dataclass
class FetchedBatch:
    samples: list[dict[str, Any]]
    payload_bytes: int
    fetch_time_sec: float
    payload_format: str


@dataclass
class SyntheticBatchClientResult:
    job_id: str
    batches_completed: int
    samples_completed: int
    metrics: list[dict[str, Any]] = field(default_factory=list)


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
        fetch_timeout_seconds: float | None = 30.0,
        show_progress: bool = True,
    ) -> None:
        self.coordinator_address = coordinator_address
        self.dataset_id = dataset_id
        self.job_id = job_id or f"job-{uuid.uuid4().hex[:8]}"
        self.lookahead_batches = lookahead_batches
        self.request_poll_interval_seconds = request_poll_interval_seconds
        self.commit_delay_seconds = commit_delay_seconds
        self.fetch_timeout_seconds = fetch_timeout_seconds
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
        miss_polls_before_batch = 0
        in_flight_polls_before_batch = 0
        failed_polls_before_batch = 0

        wait_for_ready_start = time.perf_counter()
        run_start = time.perf_counter()

        wait_total_sec = 0.0
        fetch_total_sec = 0.0
        commit_total_sec = 0.0
        batch_latency_total_sec = 0.0

        progress_bar = None
        if self.show_progress:
            progress_bar = tqdm(
                total=max_batches,
                desc=self.job_id,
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
                handle_metadata = _metadata_to_dict(handle.metadata)
                coordinator_cache_result = handle_metadata.get("cache_result", "")

                if resp.done:
                    LOGGER.info(
                        "Synthetic batch client finished job_id=%s",
                        self.job_id,
                    )
                    completed_normally = True
                    break

                if handle.status == batchflow_pb2.BATCH_HANDLE_STATUS_PENDING:
                    pending_polls_before_batch += 1

                    if coordinator_cache_result == "miss":
                        miss_polls_before_batch += 1
                    elif coordinator_cache_result == "in_flight":
                        in_flight_polls_before_batch += 1

                    time.sleep(self.request_poll_interval_seconds)
                    continue

                if handle.status == batchflow_pb2.BATCH_HANDLE_STATUS_FAILED:
                    failed_polls_before_batch += 1
                    raise RuntimeError(
                        f"Coordinator returned failed batch handle: {handle}"
                    )

                if handle.status != batchflow_pb2.BATCH_HANDLE_STATUS_READY:
                    raise RuntimeError(
                        f"Unexpected batch handle status={handle.status}"
                    )

                batch_received_at = time.perf_counter()
                wait_for_ready_time_sec = batch_received_at - wait_for_ready_start

                epoch = int(resp.epoch)
                batch_index = resp.batch_index if resp.has_batch_index else -1
                handle_status = _handle_status_name(handle.status)

                fetched = self._fetch_batch_via_worker(handle)

                if self.commit_delay_seconds > 0:
                    time.sleep(self.commit_delay_seconds)

                sample_ids = [
                    sample.get("sample_id", "")
                    for sample in fetched.samples
                ]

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

                wait_total_sec += wait_for_ready_time_sec
                fetch_total_sec += fetched.fetch_time_sec
                commit_total_sec += commit_time_sec
                batch_latency_total_sec += batch_latency_sec

                avg_wait_sec = wait_total_sec / batches_completed
                avg_fetch_sec = fetch_total_sec / batches_completed
                avg_commit_sec = commit_total_sec / batches_completed
                avg_batch_latency_sec = batch_latency_total_sec / batches_completed
                batches_per_sec = batches_completed / max(elapsed_sec, 1e-9)
                samples_per_sec = samples_completed / max(elapsed_sec, 1e-9)

                client_cache_result = (
                    "hot"
                    if pending_polls_before_batch == 0
                    else "miss"
                )

                metrics.append(
                    {
                        "timestamp_unix": time.time(),
                        "job_id": self.job_id,
                        "dataset_id": self.dataset_id,
                        "batch_id": handle.batch_id,
                        "epoch": epoch,
                        "batch_index": batch_index,
                        "handle_status": handle_status,
                        "coordinator_cache_result": coordinator_cache_result,
                        "client_cache_result": client_cache_result,
                        "dataset_format": handle.dataset_format,
                        "payload_format": fetched.payload_format,
                        "pending_polls_before_batch": pending_polls_before_batch,
                        "miss_polls_before_batch": miss_polls_before_batch,
                        "in_flight_polls_before_batch": in_flight_polls_before_batch,
                        "failed_polls_before_batch": failed_polls_before_batch,
                        "sample_ids": sample_ids,
                        "sample_count": len(fetched.samples),
                        "payload_bytes": fetched.payload_bytes,
                        "get_next_batch_time_sec": get_next_time_sec,
                        "wait_for_ready_time_sec": wait_for_ready_time_sec,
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

                if max_batches is not None and batches_completed >= max_batches:
                    LOGGER.info(
                        "Synthetic batch client reached max_batches=%s job_id=%s",
                        max_batches,
                        self.job_id,
                    )
                    completed_normally = True
                    break

                pending_polls_before_batch = 0
                miss_polls_before_batch = 0
                in_flight_polls_before_batch = 0
                failed_polls_before_batch = 0
                wait_for_ready_start = time.perf_counter()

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
        if handle.status != batchflow_pb2.BATCH_HANDLE_STATUS_READY:
            raise RuntimeError(f"batch handle is not ready: status={handle.status}")

        if handle.payload_format != PayloadFormat.JSON_RECORDS.value:
            raise RuntimeError(
                f"SyntheticBatchClient expected payload_format="
                f"{PayloadFormat.JSON_RECORDS.value}, got {handle.payload_format!r}. "
                f"Use the PyTorch client for torch_batch payloads."
            )

        if not handle.fetch_host or handle.fetch_port <= 0 or not handle.fetch_key:
            raise RuntimeError(
                f"Missing fetch info in batch handle: "
                f"fetch_host={handle.fetch_host!r} "
                f"fetch_port={handle.fetch_port!r} "
                f"fetch_key={handle.fetch_key!r}"
            )

        fetch_start = time.perf_counter()

        payload = self.worker_fetch_client.fetch_batch(
            host=handle.fetch_host,
            port=int(handle.fetch_port),
            key=handle.fetch_key,
            timeout_seconds=self.fetch_timeout_seconds,
        )

        fetch_time_sec = time.perf_counter() - fetch_start

        samples = json.loads(payload.decode("utf-8"))

        if not isinstance(samples, list):
            raise RuntimeError(
                f"Expected synthetic payload to decode to list, got {type(samples)}"
            )

        for index, sample in enumerate(samples):
            if not isinstance(sample, dict):
                raise RuntimeError(
                    f"Expected synthetic sample {index} to be dict, "
                    f"got {type(sample)}"
                )

        return FetchedBatch(
            samples=samples,
            payload_bytes=len(payload),
            fetch_time_sec=fetch_time_sec,
            payload_format=handle.payload_format,
        )


def _metadata_to_dict(items) -> dict[str, str]:
    return {item.key: item.value for item in items}


def _handle_status_name(value: int) -> str:
    mapping = {
        batchflow_pb2.BATCH_HANDLE_STATUS_PENDING: "pending",
        batchflow_pb2.BATCH_HANDLE_STATUS_READY: "ready",
        batchflow_pb2.BATCH_HANDLE_STATUS_FAILED: "failed",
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