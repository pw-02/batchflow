from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Any

from batchflow.common.core import (
    BatchHandle,
    BatchHandleStatus,
    CacheEntry,
    CacheStatus,
    Dataset,
    Job,
    JobStatus,
    MaterializeBatchTaskStatus,
    StorageClass,
    now_ms,
)
from batchflow.config.config_types import CoordinatorConfig
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.scheduler import BatchflowScheduler
from batchflow.coordinator.store import CoordinatorStore, MaterializeBatchTaskState


LOGGER = logging.getLogger("batchflow.coordinator.service")


@dataclass(frozen=True)
class TrainerRuntimeFeedback:
    data_bottleneck_percent: float = 0.0
    avg_data_time_sec: float = 0.0
    avg_compute_time_sec: float = 0.0
    avg_coordinator_wait_total_time_sec: float = 0.0
    avg_coordinator_pending_polls: float = 0.0


@dataclass(frozen=True)
class StartJobResult:
    job_id: str
    epoch: int
    next_batch_index: int


@dataclass(frozen=True)
class GetNextBatchResult:
    batch_handle: BatchHandle
    epoch: int = 0
    batch_index: int | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class FinishJobResult:
    job_id: str
    status: JobStatus
    reason: str


class CoordinatorService:
    def __init__(
        self,
        *,
        config: CoordinatorConfig,
        maintainer_interval_seconds: float = 0.01,
    ) -> None:
        self.store = CoordinatorStore()
        self.batch_coordinator = BatchCoordinator(
            default_lookahead=config.default_lookahead,
        )
        self.scheduler = BatchflowScheduler(config=config.scheduler)

        self._maintainer_interval_seconds = maintainer_interval_seconds
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._maintainer_thread = threading.Thread(
            target=self._maintainer_loop,
            name="batchflow-coordinator-maintainer",
            daemon=True,
        )
        self._maintainer_thread.start()

    def shutdown(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        self._maintainer_thread.join(timeout=5.0)

    def register_dataset(self, dataset: Dataset) -> None:
        self.store.register_dataset(dataset)

    def start_job(
        self,
        *,
        job_id: str,
        dataset_id: str,
        lookahead_batches: int = 32,
        metadata: dict[str, Any] | None = None,
    ) -> StartJobResult:
        job = Job.create(
            job_id=job_id,
            dataset_id=dataset_id,
            lookahead_batches=lookahead_batches,
            metadata=metadata or {},
        )

        self.store.start_job(job)

        self._refresh_planned_window_if_needed(job.job_id, force=True)
        self._maintain_job(job.job_id)
        self._wake_event.set()

        return StartJobResult(
            job_id=job.job_id,
            epoch=job.progress.epoch,
            next_batch_index=job.progress.next_batch_index,
        )

    def get_next_batch(
        self,
        *,
        job_id: str,
        runtime_feedback: TrainerRuntimeFeedback | None = None,
    ) -> GetNextBatchResult:
        if runtime_feedback is not None:
            self.store.update_job_runtime_metrics(
                job_id,
                data_bottleneck_percent=runtime_feedback.data_bottleneck_percent,
                avg_data_time_sec=runtime_feedback.avg_data_time_sec,
                avg_compute_time_sec=runtime_feedback.avg_compute_time_sec,
                avg_coordinator_wait_total_time_sec=(
                    runtime_feedback.avg_coordinator_wait_total_time_sec
                ),
                avg_coordinator_pending_polls=(
                    runtime_feedback.avg_coordinator_pending_polls
                ),
            )

        job = self.store.get_job(job_id)
        self.store.note_get_next_batch_call(job_id)

        dataset = self.store.get_dataset(job.dataset_id)

        if job.status != JobStatus.ACTIVE:
            handle = BatchHandle(
                batch_id="",
                cache_key="",
                status=BatchHandleStatus.FAILED,
                payload_format=dataset.payload_format,
                dataset_format=dataset.dataset_format,
                metadata={
                    "reason": f"job is not active: {job.status.value}",
                },
            )

            return GetNextBatchResult(
                batch_handle=handle,
                epoch=job.progress.epoch,
                batch_index=None,
                metadata={"done": True},
            )

        batch = self.store.get_batch(
            job_id=job.job_id,
            epoch=job.progress.epoch,
            batch_index=job.progress.next_batch_index,
        )

        if batch is None:
            self._refresh_planned_window_if_needed(job.job_id, force=True)
            batch = self.store.get_batch(
                job_id=job.job_id,
                epoch=job.progress.epoch,
                batch_index=job.progress.next_batch_index,
            )

        if batch is None:
            handle = BatchHandle(
                batch_id="",
                cache_key="",
                status=BatchHandleStatus.FAILED,
                payload_format=dataset.payload_format,
                dataset_format=dataset.dataset_format,
                metadata={
                    "reason": "no planned batch available",
                },
            )

            return GetNextBatchResult(
                batch_handle=handle,
                epoch=job.progress.epoch,
                batch_index=None,
                metadata={"done": True},
            )

        handle = self.scheduler.resolve_batch_handle(batch, self.store)
        self.store.note_batch_handle_served(job_id, handle)

        if handle.is_ready:
            job = self.store.issue_batch_to_job(
                job_id=job_id,
                batch_id=batch.batch_id,
                epoch=batch.epoch,
                batch_index=batch.batch_index,
            )

            dataset = self.store.get_dataset(job.dataset_id)

            if job.progress.next_batch_index >= dataset.batches_per_epoch:
                job = self.store.update_job_progress(
                    job.job_id,
                    job.progress.advance_to_next_epoch(),
                )
                self.store.set_planned_window(job.job_id, [])

            self._refresh_planned_window_if_needed(job.job_id, force=True)

        self._wake_event.set()

        return GetNextBatchResult(
            batch_handle=handle,
            epoch=batch.epoch,
            batch_index=batch.batch_index,
            metadata={"job_id": job_id},
        )

    def commit_batch(
        self,
        *,
        job_id: str,
        batch_id: str,
        epoch: int,
        batch_index: int,
    ) -> Job:
        job = self.store.get_job(job_id)

        if epoch > job.progress.epoch:
            raise ValueError(
                f"commit epoch is ahead of job progress: job_id={job_id} "
                f"current={job.progress.epoch} got={epoch}"
            )

        job = self.store.commit_batch(
            job_id=job_id,
            batch_id=batch_id,
            batch_index=batch_index,
        )

        self._wake_event.set()

        return job

    def finish_job(
        self,
        *,
        job_id: str,
        reason: str = "job finished",
        status: JobStatus = JobStatus.COMPLETED,
    ) -> FinishJobResult:
        job = self.store.finish_job(
            job_id,
            reason=reason,
            status=status,
        )

        self.store.set_planned_window(job_id, [])
        self._wake_event.set()

        return FinishJobResult(
            job_id=job.job_id,
            status=job.status,
            reason=job.closed_reason,
        )

    def register_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        metadata: dict[str, Any] | None = None,
    ):
        return self.store.register_worker(
            worker_id=worker_id,
            hostname=hostname,
            metadata=metadata,
        )

    def heartbeat_worker(self, worker_id: str):
        return self.store.heartbeat_worker(worker_id)

    def poll_materialize_batch_task(
        self,
        *,
        worker_id: str,
    ) -> MaterializeBatchTaskState | None:
        self.store.heartbeat_worker(worker_id)

        task_state = self.scheduler.choose_next_task_for_worker(
            worker_id,
            self.store,
        )

        if task_state is None:
            return None

        if task_state.status == MaterializeBatchTaskStatus.PENDING:
            task_state = self.store.assign_task_to_worker(
                task_state.task.task_id,
                worker_id,
            )

        return task_state

    def complete_materialize_batch_task(
        self,
        *,
        task_id: str,
        worker_id: str,
        location: str,
        size_bytes: int,
        storage_class: StorageClass,
        expires_at_ms: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MaterializeBatchTaskState:
        task_state = self.store.get_task(task_id)
        batch = task_state.task.batch

        entry = CacheEntry(
            cache_key=batch.cache_key,
            status=CacheStatus.AVAILABLE,
            storage_class=storage_class,
            location=location,
            size_bytes=size_bytes,
            worker_id=worker_id,
            created_at_ms=now_ms(),
            last_accessed_at_ms=now_ms(),
            expires_at_ms=expires_at_ms,
            metadata={
                "batch_id": batch.batch_id,
                "dataset_id": batch.dataset_id,
                "epoch": batch.epoch,
                "batch_index": batch.batch_index,
                **(metadata or {}),
            },
        )

        handle = self.scheduler.build_ready_handle(
            batch=batch,
            entry=entry,
            store=self.store,
        )

        task_state = self.store.complete_task(
            task_id,
            cache_entry=entry,
            batch_handle=handle,
        )

        self._wake_event.set()
        return task_state

    def fail_materialize_batch_task(
        self,
        *,
        task_id: str,
        reason: str,
    ) -> MaterializeBatchTaskState:
        task_state = self.store.fail_task(
            task_id,
            reason,
        )
        self._wake_event.set()
        return task_state

    def _maintainer_loop(self) -> None:
        while not self._stop_event.is_set():
            did_work = False

            for job in self.store.list_active_jobs():
                try:
                    if self._maintain_job(job.job_id):
                        did_work = True
                except Exception:
                    LOGGER.exception(
                        "Coordinator maintainer failed for job_id=%s",
                        job.job_id,
                    )

            if did_work:
                continue

            self._wake_event.wait(timeout=self._maintainer_interval_seconds)
            self._wake_event.clear()

    def _maintain_job(self, job_id: str) -> bool:
        job = self.store.get_job(job_id)

        if job.status != JobStatus.ACTIVE:
            self.store.set_planned_window(job_id, [])
            return False

        self._refresh_planned_window_if_needed(job_id)

        planned = self.store.get_planned_window(job_id)

        if not planned:
            return False

        ready_or_inflight = 0
        did_work = False

        for batch in planned:
            if batch.epoch != job.progress.epoch:
                continue

            if batch.batch_index < job.progress.next_batch_index:
                continue

            if self.store.is_batch_ready(batch.batch_id):
                ready_or_inflight += 1
                continue

            if self.store.is_batch_in_progress(batch.batch_id):
                ready_or_inflight += 1
                continue

            if ready_or_inflight >= self.scheduler.config.target_ready_batches:
                break

            if self.scheduler.should_materialize(batch, self.store):
                task = self.scheduler.build_task(
                    batch,
                    job=job,
                    store=self.store,
                )
                self.store.create_task(task)
                ready_or_inflight += 1
                did_work = True

        return did_work

    def _refresh_planned_window_if_needed(
        self,
        job_id: str,
        *,
        force: bool = False,
    ) -> None:
        job = self.store.get_job(job_id)

        if job.status != JobStatus.ACTIVE:
            self.store.set_planned_window(job_id, [])
            return

        lookahead = max(
            1,
            job.lookahead_batches or self.batch_coordinator.default_lookahead,
        )

        planned = self.store.get_planned_window(job_id)

        future_batches = [
            batch
            for batch in planned
            if batch.epoch == job.progress.epoch
            and batch.batch_index >= job.progress.next_batch_index
        ]

        if not force and len(future_batches) >= lookahead:
            return

        dataset = self.store.get_dataset(job.dataset_id)

        new_batches = self.batch_coordinator.get_batches_for_job(
            dataset=dataset,
            job=job,
        )

        self.store.set_planned_window(job_id, new_batches)