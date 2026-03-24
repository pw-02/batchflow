from __future__ import annotations

import json
import logging
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

import grpc

from batchflow.cache.local_store import LocalCacheStore
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc

LOGGER = logging.getLogger("batchflow.worker.grpc")


@dataclass
class WorkerConfig:
    worker_id: str
    planner_addr: str = "127.0.0.1:50051"
    hostname: str = socket.gethostname()
    capabilities: list[str] | None = None

    poll_interval_seconds: float = 0.5
    heartbeat_interval_seconds: float = 2.0
    records_per_second: float = 200.0

    transient_ttl_seconds: int = 60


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

    def register_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        capabilities: list[str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> batchflow_pb2.RegisterWorkerResponse:
        assert self.stub is not None
        return self.stub.RegisterWorker(
            batchflow_pb2.RegisterWorkerRequest(
                worker_id=worker_id,
                hostname=hostname,
                capabilities=list(capabilities or []),
                metadata=[
                    batchflow_pb2.KeyValue(key=str(k), value=str(v))
                    for k, v in (metadata or {}).items()
                ],
            )
        )

    def heartbeat_worker(self, worker_id: str) -> batchflow_pb2.HeartbeatWorkerResponse:
        assert self.stub is not None
        return self.stub.HeartbeatWorker(
            batchflow_pb2.HeartbeatWorkerRequest(worker_id=worker_id)
        )

    def poll_materialization_task(
        self,
        worker_id: str,
    ) -> batchflow_pb2.PollMaterializationTaskResponse:
        assert self.stub is not None
        return self.stub.PollMaterializationTask(
            batchflow_pb2.PollMaterializationTaskRequest(worker_id=worker_id)
        )

    def complete_materialization_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        location: str,
        size_bytes: int,
        storage_class: int,
        expires_at_ms: int = 0,
        metadata: dict[str, str] | None = None,
    ) -> batchflow_pb2.CompleteMaterializationTaskResponse:
        assert self.stub is not None
        return self.stub.CompleteMaterializationTask(
            batchflow_pb2.CompleteMaterializationTaskRequest(
                task_id=task_id,
                worker_id=worker_id,
                location=location,
                size_bytes=size_bytes,
                storage_class=storage_class,
                expires_at_ms=expires_at_ms,
                metadata=[
                    batchflow_pb2.KeyValue(key=str(k), value=str(v))
                    for k, v in (metadata or {}).items()
                ],
            )
        )

    def fail_materialization_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        reason: str,
    ) -> batchflow_pb2.FailMaterializationTaskResponse:
        assert self.stub is not None
        return self.stub.FailMaterializationTask(
            batchflow_pb2.FailMaterializationTaskRequest(
                task_id=task_id,
                worker_id=worker_id,
                reason=reason,
            )
        )


class WorkerRuntime:
    """
    gRPC worker runtime for planner-centric BatchFlow.

    Flow:
      - poll planner over gRPC
      - materialize task payload
      - store payload in local cache
      - report completion over gRPC
    """

    def __init__(
        self,
        *,
        config: WorkerConfig,
        planner_client: PlannerGrpcClient,
        cache_store: LocalCacheStore,
    ) -> None:
        self.config = config
        self.planner_client = planner_client
        self.cache_store = cache_store

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_heartbeat = 0.0

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def start(self) -> None:
        self.planner_client.connect()
        self.planner_client.register_worker(
            worker_id=self.config.worker_id,
            hostname=self.config.hostname,
            capabilities=self.config.capabilities or ["jsonl", "local-cache"],
            metadata={},
        )

        self._thread = threading.Thread(
            target=self._run_loop,
            name=self.config.worker_id,
            daemon=True,
        )
        self._thread.start()
        LOGGER.info("grpc worker started worker_id=%s", self.config.worker_id)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.planner_client.close()
        LOGGER.info("grpc worker stopped worker_id=%s", self.config.worker_id)

    # -------------------------------------------------------------------------
    # Main loop
    # -------------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            task_id: Optional[str] = None

            try:
                self._maybe_heartbeat()

                resp = self.planner_client.poll_materialization_task(self.config.worker_id)
                if not resp.has_task:
                    time.sleep(self.config.poll_interval_seconds)
                    continue

                task = resp.task
                spec = task.batch_spec
                task_id = task.task_id

                LOGGER.info(
                    "worker_id=%s materializing task_id=%s batch_id=%s job_id=%s batch_index=%s storage_class=%s",
                    self.config.worker_id,
                    task.task_id,
                    spec.batch_id,
                    spec.job_id,
                    spec.batch_index,
                    task.storage_class,
                )

                payload = self._materialize_payload(spec)

                if task.storage_class == batchflow_pb2.STORAGE_CLASS_REUSABLE:
                    location = self.cache_store.put_reusable(
                        spec.cache_key,
                        payload,
                        metadata={
                            "batch_id": spec.batch_id,
                            "job_id": spec.job_id,
                            "batch_index": spec.batch_index,
                        },
                    )
                    expires_at_ms = 0
                elif task.storage_class == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
                    location = self.cache_store.put_transient(
                        spec.batch_id,
                        payload,
                        ttl_seconds=self.config.transient_ttl_seconds,
                        metadata={
                            "batch_id": spec.batch_id,
                            "job_id": spec.job_id,
                            "batch_index": spec.batch_index,
                        },
                    )
                    meta = self.cache_store.get_metadata(
                        spec.batch_id,
                        storage_class=_storage_class_proto_to_model(task.storage_class),
                    )
                    expires_at_ms = int(meta["expires_at_ms"]) if meta and meta.get("expires_at_ms") else 0
                else:
                    raise ValueError(f"unknown storage_class={task.storage_class}")

                self.planner_client.complete_materialization_task(
                    task_id=task.task_id,
                    worker_id=self.config.worker_id,
                    location=location,
                    size_bytes=len(payload),
                    storage_class=task.storage_class,
                    expires_at_ms=expires_at_ms,
                    metadata={},
                )

                LOGGER.info(
                    "worker_id=%s completed task_id=%s batch_id=%s location=%s",
                    self.config.worker_id,
                    task.task_id,
                    spec.batch_id,
                    location,
                )

                self.cache_store.cleanup_expired_transient()

            except Exception as exc:
                LOGGER.exception("worker_id=%s failed in loop: %s", self.config.worker_id, exc)
                if task_id is not None:
                    try:
                        self.planner_client.fail_materialization_task(
                            task_id=task_id,
                            worker_id=self.config.worker_id,
                            reason=str(exc),
                        )
                    except Exception:
                        LOGGER.exception("worker_id=%s failed to report task failure", self.config.worker_id)
                time.sleep(self.config.poll_interval_seconds)

    def _maybe_heartbeat(self) -> None:
        now = time.time()
        if now - self._last_heartbeat >= self.config.heartbeat_interval_seconds:
            self.planner_client.heartbeat_worker(self.config.worker_id)
            self._last_heartbeat = now

    # -------------------------------------------------------------------------
    # Materialization
    # -------------------------------------------------------------------------

    def _materialize_payload(self, spec: batchflow_pb2.BatchSpec) -> bytes:
        """
        Deterministic synthetic materialization for now.
        """
        if self.config.records_per_second > 0:
            simulated_delay = len(spec.ordered_samples) / self.config.records_per_second
            time.sleep(simulated_delay)

        rows: list[Dict[str, Any]] = []
        for sample in spec.ordered_samples:
            try:
                shard_num = int(sample.shard_id.split("-")[-1])
            except Exception:
                shard_num = 0

            x = int(sample.offset) + shard_num * 1000
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "shard_id": sample.shard_id,
                    "offset": int(sample.offset),
                    "x": x,
                    "x2": x * 2,
                    "label": x % 3,
                    "batch_id": spec.batch_id,
                    "batch_index": int(spec.batch_index),
                    "job_id": spec.job_id,
                    "epoch": int(spec.epoch),
                    "rank": int(spec.rank),
                }
            )

        return json.dumps(rows, separators=(",", ":")).encode("utf-8")


def _storage_class_proto_to_model(value: int):
    from batchflow.common.models import StorageClass

    if value == batchflow_pb2.STORAGE_CLASS_REUSABLE:
        return StorageClass.REUSABLE
    if value == batchflow_pb2.STORAGE_CLASS_TRANSIENT:
        return StorageClass.TRANSIENT
    raise ValueError(f"unknown storage_class={value}")


def make_default_worker(
    *,
    planner_addr: str,
    cache_root: str,
    worker_id: Optional[str] = None,
) -> WorkerRuntime:
    worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
    cache_store = LocalCacheStore(root_dir=cache_root, worker_id=worker_id)
    config = WorkerConfig(
        worker_id=worker_id,
        planner_addr=planner_addr,
    )
    planner_client = PlannerGrpcClient(planner_addr=planner_addr)

    return WorkerRuntime(
        config=config,
        planner_client=planner_client,
        cache_store=cache_store,
    )