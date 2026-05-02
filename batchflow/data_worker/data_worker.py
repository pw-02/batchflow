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
            "worker started worker_id=%s fetch_addr=%s:%s",
            self.worker_id,
            self.fetch_host,
            self.fetch_port,
        )

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=5.0)

        if self._data_server is not None:
            self._data_server.stop(0)

        self.coordinator_client.close()

        LOGGER.info("worker stopped worker_id=%s", self.worker_id)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task_id: str | None = None

            try:
                self._maybe_heartbeat()

                resp = self.coordinator_client.poll_materialization_task(
                    self.worker_id,
                )

                if not resp.has_task:
                    time.sleep(self.poll_interval_seconds)
                    continue

                task = resp.task
                spec = task.batch_spec
                task_id = task.task_id

                materialized = self.materializer.materialize(spec)

                if task.storage_class == batchflow_pb2.STORAGE_CLASS_REUSABLE:
                    fetch_key = spec.cache_key
                    expires_at_ms = self.payload_store.put(
                        key=fetch_key,
                        storage_class=batchflow_pb2.STORAGE_CLASS_REUSABLE,
                        payload=materialized.payload,
                    )

                elif task.storage_class == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
                    fetch_key = spec.batch_id
                    expires_at_ms = self.payload_store.put(
                        key=fetch_key,
                        storage_class=batchflow_pb2.STORAGE_CLASS_TRANSIENT,
                        payload=materialized.payload,
                        ttl_seconds=self.transient_ttl,
                    )

                else:
                    raise ValueError(f"unknown storage_class={task.storage_class}")

                self.coordinator_client.complete_materialization_task(
                    task_id=task.task_id,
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
                    },
                )

                self.payload_store.cleanup_expired()

            except Exception as exc:
                LOGGER.exception(
                    "worker_id=%s failed in loop: %s",
                    self.worker_id,
                    exc,
                )

                if task_id is not None:
                    try:
                        self.coordinator_client.fail_materialization_task(
                            task_id=task_id,
                            worker_id=self.worker_id,
                            reason=str(exc),
                        )
                    except Exception:
                        LOGGER.exception(
                            "worker_id=%s failed to report task failure",
                            self.worker_id,
                        )

                time.sleep(self.poll_interval_seconds)

    def _maybe_heartbeat(self) -> None:
        now = time.time()

        if now - self._last_heartbeat >= self.heartbeat_interval_seconds:
            self.coordinator_client.heartbeat_worker(self.worker_id)
            self._last_heartbeat = now