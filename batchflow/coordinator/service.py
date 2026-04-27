from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

from batchflow.common.models import (
    BatchHandle,
    CacheEntry,
    CacheStatus,
    DatasetManifest,
    DeliveryMode,
    JobState,
    JobStatus,
    StorageClass,
    now_ms,
)
from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.scheduler import BatchflowScheduler
from batchflow.coordinator.store import CoordinatorStore, CoordinatorStore, TaskState, TaskStatus


@dataclass(frozen=True)
class OpenJobRequest:
    job_id: str
    dataset_id: str
    dataset_version: str
    pipeline_id: str
    pipeline_version: str
    epoch: int
    rank: int
    world_size: int
    batch_size: int
    drop_last: bool = False
    shuffle: bool = True
    seed: int = 0
    lookahead_batches: int = 32
    metadata: dict | None = None


@dataclass(frozen=True)
class OpenJobResponse:
    job_id: str
    next_batch_index: int


@dataclass(frozen=True)
class TrainerRuntimeFeedback:
    data_bottleneck_percent: float = 0.0
    avg_data_time_sec: float = 0.0
    avg_compute_time_sec: float = 0.0
    avg_coordinator_wait_total_time_sec: float = 0.0
    avg_coordinator_pending_polls: float = 0.0


@dataclass(frozen=True)
class GetNextBatchRequest:
    job_id: str
    runtime_feedback: TrainerRuntimeFeedback | None = None


@dataclass(frozen=True)
class GetNextBatchResponse:
    batch_handle: BatchHandle
    batch_index: Optional[int] = None
    metadata: dict | None = None


@dataclass(frozen=True)
class CommitBatchRequest:
    job_id: str
    batch_id: str
    batch_index: int


@dataclass(frozen=True)
class CloseJobRequest:
    job_id: str
    reason: str = "trainer closed job"
    status: JobStatus = JobStatus.CANCELLED


@dataclass(frozen=True)
class CloseJobResponse:
    job_id: str
    status: JobStatus
    reason: str


@dataclass(frozen=True)
class PollTaskRequest:
    worker_id: str


@dataclass(frozen=True)
class CompleteTaskRequest:
    task_id: str
    worker_id: str
    location: str
    size_bytes: int
    storage_class: StorageClass
    expires_at_ms: int | None = None
    metadata: dict | None = None


@dataclass(frozen=True)
class FailTaskRequest:
    task_id: str
    worker_id: str
    reason: str


class CoordinatorService:
    def __init__(
        self,
        *,
        store: CoordinatorStore,
        batch_coordinator: RollingBatchcoordinator | None = None,
        scheduler: BatchflowScheduler | None = None,
        maintainer_interval_seconds: float = 0.01,
    ) -> None:
        self.store = store
        self.batch_coordinator = batch_coordinator or RollingBatchcoordinator()
        self.scheduler = scheduler or BatchflowScheduler()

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

    def register_dataset(self, manifest: DatasetManifest) -> None:
        self.store.register_dataset(manifest)

    def open_job(self, req: OpenJobRequest) -> OpenJobResponse:
        job = JobState.create(
            job_id=req.job_id,
            dataset_id=req.dataset_id,
            dataset_version=req.dataset_version,
            pipeline_id=req.pipeline_id,
            pipeline_version=req.pipeline_version,
            epoch=req.epoch,
            rank=req.rank,
            world_size=req.world_size,
            batch_size=req.batch_size,
            drop_last=req.drop_last,
            shuffle=req.shuffle,
            seed=req.seed,
            metadata=req.metadata or {},
        )

        self.store.open_job(job)

        # Prime immediately so first GetNextBatch is cheap.
        self._refresh_planned_window_if_needed(job.job_id, force=True)
        self._maintain_job(job.job_id)
        self._wake_event.set()

        return OpenJobResponse(
            job_id=job.job_id,
            next_batch_index=job.cursor.next_batch_index,
        )
    
    def get_next_batch(self, req: GetNextBatchRequest) -> GetNextBatchResponse:

        fb = getattr(req, "runtime_feedback", None)

        if fb is not None:
            self.store.update_job_runtime_metrics(
                req.job_id,
                data_bottleneck_percent=float(getattr(fb, "data_bottleneck_percent", 0.0)),
                avg_data_time_sec=float(getattr(fb, "avg_data_time_sec", 0.0)),
                avg_compute_time_sec=float(getattr(fb, "avg_compute_time_sec", 0.0)),
                avg_coordinator_wait_total_time_sec=float(
                    getattr(fb, "avg_coordinator_wait_total_time_sec", 0.0)
                ),
                avg_coordinator_pending_polls=float(
                    getattr(fb, "avg_coordinator_pending_polls", 0.0)
                ),
            )

        # if req.HasField("runtime_feedback"):
        #     fb = req.runtime_feedback
        #     self.store.update_job_runtime_metrics(
        #         req.job_id,
        #         data_bottleneck_percent=fb.data_bottleneck_percent,
        #         avg_data_time_sec=fb.avg_data_time_sec,
        #         avg_compute_time_sec=fb.avg_compute_time_sec,
        #         avg_coordinator_wait_total_time_sec=fb.avg_coordinator_wait_total_time_sec,
        #         avg_coordinator_pending_polls=fb.avg_coordinator_pending_polls,
        #     )

        job = self.store.get_job(req.job_id)
        self.store.note_get_next_batch_call(req.job_id)

        if job.status != JobStatus.OPEN:
            return GetNextBatchResponse(
                batch_handle=BatchHandle(
                    batch_id="",
                    cache_key="",
                    delivery_mode=DeliveryMode.FAILED,
                    location="",
                    metadata={"reason": f"job is not open: {job.status.value}"},
                ),
                batch_index=None,
                metadata={"done": True},
            )

        spec = self.store.get_batch_spec(job.job_id, job.cursor.next_batch_index)

        # Rare fallback if window is not ready enough yet.
        if spec is None:
            self._refresh_planned_window_if_needed(job.job_id, force=True)
            spec = self.store.get_batch_spec(job.job_id, job.cursor.next_batch_index)


        # metrics = self.store.get_job_metrics(req.job_id)
        # print(
        #     f"job={req.job_id} "
        #     f"bottleneck={metrics.data_bottleneck_percent:.3f} "
        #     f"data={metrics.avg_data_time_sec:.3f} "
        #     f"compute={metrics.avg_compute_time_sec:.3f}"
        # )
        if spec is None:
            return GetNextBatchResponse(
                batch_handle=BatchHandle(
                    batch_id="",
                    cache_key="",
                    delivery_mode=DeliveryMode.FAILED,
                    location="",
                    metadata={"reason": "no more planned batches"},
                ),
                batch_index=None,
                metadata={"done": True},
            )

        handle = self.scheduler.resolve_batch_handle(spec, self.store)

        # Nudge maintainer to keep future work warm.
        self._wake_event.set()

        return GetNextBatchResponse(
            batch_handle=handle,
            batch_index=spec.batch_index,
            metadata={"job_id": req.job_id},
        )

    def commit_batch(self, req: CommitBatchRequest) -> JobState:
        job = self.store.commit_batch(req.job_id, req.batch_id, req.batch_index)
        self._wake_event.set()
        return job

    def close_job(self, req: CloseJobRequest) -> CloseJobResponse:
        job = self.store.close_job(
            req.job_id,
            reason=req.reason,
            status=req.status,
        )
        self.store.set_planned_window(req.job_id, [])
        self.batch_coordinator.invalidate_job_epoch_plan(job=job)
        self._wake_event.set()
        return CloseJobResponse(
            job_id=job.job_id,
            status=job.status,
            reason=job.closed_reason,
        )

    def register_worker(
        self,
        *,
        worker_id: str,
        hostname: str,
        capabilities: list[str] | None = None,
        metadata: dict | None = None,
    ):
        return self.store.register_worker(
            worker_id=worker_id,
            hostname=hostname,
            capabilities=capabilities,
            metadata=metadata,
        )

    def heartbeat_worker(self, worker_id: str):
        return self.store.heartbeat_worker(worker_id)

    def poll_materialization_task(self, req: PollTaskRequest) -> Optional[TaskState]:
        self.store.heartbeat_worker(req.worker_id)

        task_state = self.scheduler.choose_next_task_for_worker(req.worker_id, self.store)
        if task_state is None:
            return None

        if task_state.status == TaskStatus.PENDING:
            task_state = self.store.assign_task_to_worker(task_state.task.task_id, req.worker_id)
        return task_state

    def complete_materialization_task(self, req: CompleteTaskRequest) -> TaskState:
        task_state = self.store.get_task(req.task_id)
        spec = task_state.task.batch_spec

        entry = CacheEntry(
            cache_key=spec.cache_key,
            status=CacheStatus.READY,
            storage_class=req.storage_class,
            location=req.location,
            size_bytes=req.size_bytes,
            worker_id=req.worker_id,
            created_at_ms=now_ms(),
            last_accessed_at_ms=now_ms(),
            expires_at_ms=req.expires_at_ms,
            metadata={
                "batch_id": spec.batch_id,
                "job_id": spec.job_id,
                "batch_index": spec.batch_index,
                **(req.metadata or {}),
            },
        )

        handle = self.scheduler.build_ready_handle(spec=spec, entry=entry)
        out = self.store.complete_task(req.task_id, cache_entry=entry, batch_handle=handle)

        self._wake_event.set()
        return out

    def fail_materialization_task(self, req: FailTaskRequest) -> TaskState:
        out = self.store.fail_task(req.task_id, req.reason)
        self._wake_event.set()
        return out

    def _maintainer_loop(self) -> None:
        while not self._stop_event.is_set():
            did_work = False

            for job in self.store.list_active_jobs():
                try:
                    if self._maintain_job(job.job_id):
                        did_work = True
                except Exception:
                    # keep coordinator resilient
                    pass

            if did_work:
                continue

            self._wake_event.wait(timeout=self._maintainer_interval_seconds)
            self._wake_event.clear()

    def _maintain_job(self, job_id: str) -> bool:
        job = self.store.get_job(job_id)
        if job.status != JobStatus.OPEN:
            self.store.set_planned_window(job_id, [])
            return False

        # Only extend / rebuild when the future window is too short.
        self._refresh_planned_window_if_needed(job_id)

        planned = self.store.get_planned_window(job_id)
        if not planned:
            return False

        ready_or_inflight = 0
        did_work = False

        for spec in planned:
            if spec.batch_index < job.cursor.next_batch_index:
                continue

            if self.store.is_batch_ready(spec.batch_id):
                ready_or_inflight += 1
                continue

            if self.store.is_batch_in_progress(spec.batch_id):
                ready_or_inflight += 1
                continue

            if ready_or_inflight >= self.scheduler.config.ready_ahead_target:
                break

            if self.scheduler.should_materialize(spec, self.store):
                task = self.scheduler.build_task(spec, self.store)
                self.store.create_task(task)
                ready_or_inflight += 1
                did_work = True

        return did_work

    def _refresh_planned_window_if_needed(self, job_id: str, *, force: bool = False) -> None:
        job = self.store.get_job(job_id)
        if job.status != JobStatus.OPEN:
            self.store.set_planned_window(job_id, [])
            return

        lookahead = max(1, job.lookahead_batches or self.batch_coordinator.lookahead_default)
        planned = self.store.get_planned_window(job_id)

        future_specs = [
            spec
            for spec in planned
            if spec.batch_index >= job.cursor.next_batch_index
        ]

        if not force and len(future_specs) >= lookahead:
            return

        manifest = self.store.get_dataset(job.dataset_id, job.dataset_version)

        if not future_specs or force:
            start = max(0, job.cursor.next_batch_index)
            end = start + lookahead
            new_specs = self.batch_coordinator.plan_range(
                manifest=manifest,
                job=job,
                start_batch_index=start,
                end_batch_index=end,
            )
            self.store.set_planned_window(job_id, new_specs)
            return

        # Incremental tail extension.
        max_existing_index = max(spec.batch_index for spec in future_specs)
        start = max_existing_index + 1
        target_end = max(job.cursor.next_batch_index + lookahead, start)

        if start >= target_end:
            return

        appended = self.batch_coordinator.plan_range(
            manifest=manifest,
            job=job,
            start_batch_index=start,
            end_batch_index=target_end,
        )

        merged = future_specs + appended
        merged = merged[:lookahead]
        self.store.set_planned_window(job_id, merged)


