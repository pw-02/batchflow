from __future__ import annotations

import json
import logging
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, Optional

from batchflow.cache.local_store import LocalCacheStore
from batchflow.common.models import StorageClass
from batchflow.coordinator.service import (
    CompleteTaskRequest,
    FailTaskRequest,
    coordinatorService,
    PollTaskRequest,
)

LOGGER = logging.getLogger("batchflow.worker")


@dataclass
class WorkerConfig:
    worker_id: str
    hostname: str = socket.gethostname()
    capabilities: list[str] | None = None

    poll_interval_seconds: float = 0.5
    heartbeat_interval_seconds: float = 2.0
    records_per_second: float = 200.0

    transient_ttl_seconds: int = 60


class WorkerRuntime:
    """
    Plain-Python worker runtime for the coordinator-centric architecture.

    Flow:
      - poll coordinatorService for a MaterializationTask
      - materialize the BatchSpec payload
      - store payload in LocalCacheStore
      - report completion back to coordinatorService
    """

    def __init__(
        self,
        *,
        config: WorkerConfig,
        coordinator_service: coordinatorService,
        cache_store: LocalCacheStore,
    ) -> None:
        self.config = config
        self.coordinator_service = coordinator_service
        self.cache_store = cache_store

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_heartbeat = 0.0

    # -------------------------------------------------------------------------
    # Lifecycle
    # -------------------------------------------------------------------------

    def start(self) -> None:
        self.coordinator_service.register_worker(
            worker_id=self.config.worker_id,
            hostname=self.config.hostname,
            capabilities=self.config.capabilities or ["jsonl", "local-cache"],
            metadata={},
        )

        self._thread = threading.Thread(target=self._run_loop, name=self.config.worker_id, daemon=True)
        self._thread.start()
        LOGGER.info("worker started worker_id=%s", self.config.worker_id)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        LOGGER.info("worker stopped worker_id=%s", self.config.worker_id)

    # -------------------------------------------------------------------------
    # Main loop
    # -------------------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._maybe_heartbeat()

                task_state = self.coordinator_service.poll_materialization_task(
                    PollTaskRequest(worker_id=self.config.worker_id)
                )

                if task_state is None:
                    time.sleep(self.config.poll_interval_seconds)
                    continue

                task = task_state.task
                spec = task.batch_spec

                # LOGGER.info(
                #     "worker_id=%s materializing task_id=%s batch_id=%s job_id=%s batch_index=%s storage_class=%s",
                #     self.config.worker_id,
                #     task.task_id,
                #     spec.batch_id,
                #     spec.job_id,
                #     spec.batch_index,
                #     task.storage_class.value,
                # )

                payload = self._materialize_payload(spec)

                if task.storage_class == StorageClass.REUSABLE:
                    location = self.cache_store.put_reusable(
                        spec.cache_key,
                        payload,
                        metadata={
                            "batch_id": spec.batch_id,
                            "job_id": spec.job_id,
                            "batch_index": spec.batch_index,
                        },
                    )
                    expires_at_ms = None
                else:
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
                    meta = self.cache_store.get_metadata(spec.batch_id, StorageClass.TRANSIENT)
                    expires_at_ms = meta["expires_at_ms"] if meta is not None else None

                self.coordinator_service.complete_materialization_task(
                    CompleteTaskRequest(
                        task_id=task.task_id,
                        worker_id=self.config.worker_id,
                        location=location,
                        size_bytes=len(payload),
                        storage_class=task.storage_class,
                        expires_at_ms=expires_at_ms,
                        metadata={},
                    )
                )

                # LOGGER.info(
                #     "worker_id=%s completed task_id=%s batch_id=%s location=%s",
                #     self.config.worker_id,
                #     task.task_id,
                #     spec.batch_id,
                #     location,
                # )

                self.cache_store.cleanup_expired_transient()

            except Exception as exc:
                LOGGER.exception("worker_id=%s failed in loop: %s", self.config.worker_id, exc)
                try:
                    if "task_state" in locals() and task_state is not None:
                        self.coordinator_service.fail_materialization_task(
                            FailTaskRequest(
                                task_id=task_state.task.task_id,
                                worker_id=self.config.worker_id,
                                reason=str(exc),
                            )
                        )
                except Exception:
                    LOGGER.exception("worker_id=%s failed to report task failure", self.config.worker_id)
                time.sleep(self.config.poll_interval_seconds)

    def _maybe_heartbeat(self) -> None:
        now = time.time()
        if now - self._last_heartbeat >= self.config.heartbeat_interval_seconds:
            self.coordinator_service.heartbeat_worker(self.config.worker_id)
            self._last_heartbeat = now

    # -------------------------------------------------------------------------
    # Materialization
    # -------------------------------------------------------------------------

    def _materialize_payload(self, spec) -> bytes:
        """
        Deterministic fake materialization.

        For now, each SampleRef becomes a JSON object. Later this is where:
          - file I/O
          - decode
          - tokenize
          - augment
          - collate
        would happen.
        """
        # Simulate compute cost proportional to batch size.
        if self.config.records_per_second > 0:
            simulated_delay = len(spec.ordered_samples) / self.config.records_per_second
            time.sleep(simulated_delay)

        rows: list[Dict[str, Any]] = []
        for sample in spec.ordered_samples:
            # Deterministic synthetic record for now.
            x = sample.offset + int(sample.shard_id.split("-")[-1]) * 1000
            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "shard_id": sample.shard_id,
                    "offset": sample.offset,
                    "x": x,
                    "x2": x * 2,
                    "label": x % 3,
                    "batch_id": spec.batch_id,
                    "batch_index": spec.batch_index,
                    "job_id": spec.job_id,
                    "epoch": spec.epoch,
                    "rank": spec.rank,
                }
            )

        return json.dumps(rows, separators=(",", ":")).encode("utf-8")


def make_default_worker(
    *,
    coordinator_service: coordinatorService,
    cache_root: str,
    worker_id: Optional[str] = None,
) -> WorkerRuntime:
    worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
    cache_store = LocalCacheStore(root_dir=cache_root, worker_id=worker_id)
    config = WorkerConfig(worker_id=worker_id)

    return WorkerRuntime(
        config=config,
        coordinator_service=coordinator_service,
        cache_store=cache_store,
    )