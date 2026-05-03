from __future__ import annotations

import logging
import threading
import time

import grpc

from batchflow.clients.coordinator_client import CoordinatorGrpcClient
from batchflow.data_worker.materializers import BatchMaterializer
from batchflow.data_worker.payload_store import InMemoryPayloadStore
from batchflow.data_worker.worker_grpc_service import serve_worker_data_grpc
from batchflow.proto import batchflow_pb2


LOGGER = logging.getLogger("batchflow.worker")


class DataWorker:
    def __init__(
        self,
        *,
        worker_id: str,
        coordinator_address: str,
        hostname: str,
        fetch_host: str,
        fetch_port: int,
        poll_interval_seconds: float,
        heartbeat_interval_seconds: float,
        s3_fetch_threads: int,
        decode_threads: int,
        transient_ttl: int,
    ) -> None:
        self.worker_id = worker_id
        self.coordinator_address = coordinator_address
        self.hostname = hostname
        self.fetch_host = fetch_host
        self.fetch_port = fetch_port
        self.poll_interval_seconds = poll_interval_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.transient_ttl = transient_ttl

        self.coordinator_client = CoordinatorGrpcClient(coordinator_address)
        self.payload_store = InMemoryPayloadStore()
        self.materializer = BatchMaterializer(
            s3_fetch_threads=s3_fetch_threads,
            decode_threads=decode_threads,
        )

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_heartbeat = 0.0
        self._data_server: grpc.Server | None = None

    def start(self) -> None:
        LOGGER.info(
            f"Starting worker "
            f"worker_id={self.worker_id} "
            f"coordinator_address={self.coordinator_address} "
            f"fetch_address={self.fetch_host}:{self.fetch_port}"
        )

        self._data_server = serve_worker_data_grpc(
            payload_store=self.payload_store,
            host=self.fetch_host,
            port=self.fetch_port,
        )

        self.coordinator_client.connect()

        self.coordinator_client.register_worker(
            worker_id=self.worker_id,
            hostname=self.hostname,
            metadata={
                "fetch_host": self.fetch_host,
                "fetch_port": str(self.fetch_port),
            },
        )

        self._thread = threading.Thread(
            target=self._run_loop,
            name=self.worker_id,
            daemon=True,
        )
        self._thread.start()

        LOGGER.info(
            f"Worker started "
            f"worker_id={self.worker_id} "
            f"fetch_address={self.fetch_host}:{self.fetch_port}"
        )

    def stop(self) -> None:
        LOGGER.info(f"Stopping worker worker_id={self.worker_id}")

        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=5.0)

        if self._data_server is not None:
            self._data_server.stop(0)

        self.coordinator_client.close()

        LOGGER.info(f"Worker stopped worker_id={self.worker_id}")

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task_id: str | None = None

            try:
                self._maybe_heartbeat()

                resp = self.coordinator_client.poll_materialize_batch_task(
                    self.worker_id,
                )

                if not resp.has_task:
                    time.sleep(self.poll_interval_seconds)
                    continue

                task = resp.task
                batch = task.batch
                task_id = task.task_id

                LOGGER.info(
                    f"Picked materialization task "
                    f"worker_id={self.worker_id} "
                    f"task_id={task_id} "
                    f"job_id={task.job_id} "
                    f"batch_id={batch.batch_id} "
                    f"dataset_id={batch.dataset_id} "
                    f"epoch={batch.epoch} "
                    f"batch_index={batch.batch_index} "
                    f"storage_class={task.storage_class}"
                )

                materialize_start = time.perf_counter()
                materialized = self.materializer.materialize(batch)
                materialize_time_sec = time.perf_counter() - materialize_start

                LOGGER.info(
                    f"Materialized batch "
                    f"worker_id={self.worker_id} "
                    f"task_id={task_id} "
                    f"batch_id={batch.batch_id} "
                    f"payload_bytes={len(materialized.payload)} "
                    f"payload_format={materialized.payload_format} "
                    f"duration_sec={materialize_time_sec:.4f}"
                )

                if task.storage_class not in (
                    batchflow_pb2.STORAGE_CLASS_REUSABLE,
                    batchflow_pb2.STORAGE_CLASS_TRANSIENT,
                ):
                    raise ValueError(f"unknown storage_class={task.storage_class}")

                fetch_key = batch.batch_id
                ttl_seconds = (
                    self.transient_ttl
                    if task.storage_class == batchflow_pb2.STORAGE_CLASS_TRANSIENT
                    else None
                )

                expires_at_ms = self.payload_store.put(
                    key=fetch_key,
                    storage_class=task.storage_class,
                    payload=materialized.payload,
                    ttl_seconds=ttl_seconds,
                )

                LOGGER.info(
                    f"Stored batch payload "
                    f"worker_id={self.worker_id} "
                    f"task_id={task_id} "
                    f"batch_id={batch.batch_id} "
                    f"fetch_key={fetch_key} "
                    f"storage_class={task.storage_class} "
                    f"payload_bytes={len(materialized.payload)} "
                    f"expires_at_ms={expires_at_ms}"
                )

                self.coordinator_client.complete_materialize_batch_task(
                    task_id=task_id,
                    worker_id=self.worker_id,
                    location=f"grpc://{self.fetch_host}:{self.fetch_port}",
                    size_bytes=len(materialized.payload),
                    storage_class=task.storage_class,
                    expires_at_ms=expires_at_ms,
                    metadata={
                        "fetch_host": self.fetch_host,
                        "fetch_port": str(self.fetch_port),
                        "fetch_key": fetch_key,
                        "payload_format": materialized.payload_format,
                        "materialize_time_sec": f"{materialize_time_sec:.6f}",
                    },
                )

                LOGGER.info(
                    f"Completed materialization task "
                    f"worker_id={self.worker_id} "
                    f"task_id={task_id} "
                    f"batch_id={batch.batch_id}"
                )

                self.payload_store.cleanup_expired()

            except Exception as exc:
                LOGGER.exception(
                    f"Worker loop failed "
                    f"worker_id={self.worker_id} "
                    f"task_id={task_id or ''} "
                    f"error={exc}"
                )

                if task_id is not None:
                    try:
                        self.coordinator_client.fail_materialize_batch_task(
                            task_id=task_id,
                            worker_id=self.worker_id,
                            reason=str(exc),
                        )
                    except Exception as report_exc:
                        LOGGER.exception(
                            f"Failed to report materialization task failure "
                            f"worker_id={self.worker_id} "
                            f"task_id={task_id} "
                            f"error={report_exc}"
                        )

                time.sleep(self.poll_interval_seconds)

    def _maybe_heartbeat(self) -> None:
        now = time.time()

        if now - self._last_heartbeat >= self.heartbeat_interval_seconds:
            self.coordinator_client.heartbeat_worker(self.worker_id)
            self._last_heartbeat = now