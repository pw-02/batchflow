from __future__ import annotations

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
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.scheduler import BatchflowScheduler
from batchflow.planner.store import PlannerStore, TaskState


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
class GetNextBatchRequest:
    job_id: str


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


class PlannerService:
    def __init__(
        self,
        *,
        store: PlannerStore,
        batch_planner: RollingBatchPlanner | None = None,
        scheduler: BatchflowScheduler | None = None,
    ) -> None:
        self.store = store
        self.batch_planner = batch_planner or RollingBatchPlanner()
        self.scheduler = scheduler or BatchflowScheduler()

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
            lookahead_batches=req.lookahead_batches,
            metadata=req.metadata or {},
        )

        self.store.open_job(job)
        self._refresh_planned_window(job.job_id)
        return OpenJobResponse(job_id=req.job_id, next_batch_index=job.cursor.next_batch_index)

    def get_next_batch(self, req: GetNextBatchRequest) -> GetNextBatchResponse:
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

        self._refresh_planned_window(job.job_id)

        spec = self.scheduler.choose_next_batch_for_job(req.job_id, self.store)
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

        if handle.delivery_mode == DeliveryMode.PENDING and not self.store.is_batch_in_progress(spec.batch_id):
            if self.scheduler.should_materialize(spec, self.store):
                task = self.scheduler.build_task(spec, self.store)
                self.store.create_task(task)
                handle = self.scheduler.resolve_batch_handle(spec, self.store)

        return GetNextBatchResponse(
            batch_handle=handle,
            batch_index=spec.batch_index,
            metadata={"job_id": req.job_id},
        )

    def commit_batch(self, req: CommitBatchRequest) -> JobState:
        job = self.store.commit_batch(req.job_id, req.batch_id, req.batch_index)
        self._refresh_planned_window(req.job_id)
        return job

    def close_job(self, req: CloseJobRequest) -> CloseJobResponse:
        job = self.store.close_job(
            req.job_id,
            reason=req.reason,
            status=req.status,
        )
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

        if task_state.status.value == "pending":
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
        return self.store.complete_task(req.task_id, cache_entry=entry, batch_handle=handle)

    def fail_materialization_task(self, req: FailTaskRequest) -> TaskState:
        return self.store.fail_task(req.task_id, req.reason)

    def _refresh_planned_window(self, job_id: str) -> None:
        job = self.store.get_job(job_id)
        if job.status != JobStatus.OPEN:
            self.store.set_planned_window(job_id, [])
            return

        manifest = self.store.get_dataset(job.dataset_id, job.dataset_version)
        specs = self.batch_planner.plan_window(manifest=manifest, job=job)
        self.store.set_planned_window(job_id, specs)