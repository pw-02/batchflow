from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from batchflow.common.models import (
    BatchHandle,
    BatchSpec,
    CacheEntry,
    CacheStatus,
    DatasetManifest,
    DeliveryMode,
    JobState,
    JobStatus,
    MaterializationTask,
    now_ms,
)


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class WorkerState:
    worker_id: str
    hostname: str
    capabilities: List[str] = field(default_factory=list)
    registered_at_ms: int = field(default_factory=now_ms)
    last_heartbeat_at_ms: int = field(default_factory=now_ms)
    active_task_ids: set[str] = field(default_factory=set)
    metadata: dict = field(default_factory=dict)

    def touch(self) -> None:
        self.last_heartbeat_at_ms = now_ms()


@dataclass
class TaskState:
    task: MaterializationTask
    status: TaskStatus = TaskStatus.PENDING
    assigned_worker_id: Optional[str] = None
    created_at_ms: int = field(default_factory=now_ms)
    assigned_at_ms: Optional[int] = None
    completed_at_ms: Optional[int] = None
    failed_at_ms: Optional[int] = None
    failure_reason: str = ""

    def mark_running(self, worker_id: str) -> None:
        self.status = TaskStatus.RUNNING
        self.assigned_worker_id = worker_id
        self.assigned_at_ms = now_ms()

    def mark_completed(self) -> None:
        self.status = TaskStatus.COMPLETED
        self.completed_at_ms = now_ms()

    def mark_failed(self, reason: str) -> None:
        self.status = TaskStatus.FAILED
        self.failed_at_ms = now_ms()
        self.failure_reason = reason

    def mark_cancelled(self, reason: str) -> None:
        self.status = TaskStatus.CANCELLED
        self.failed_at_ms = now_ms()
        self.failure_reason = reason


@dataclass
class JobMetrics:
    get_next_batch_calls: int = 0
    pending_batch_requests: int = 0
    reusable_hits: int = 0
    transient_hits: int = 0
    pending_responses: int = 0
    materializations: int = 0
    last_commit_at_ms: Optional[int] = None

    # New runtime metrics from trainer
    data_bottleneck_percent: float = 0.0
    avg_data_time_sec: float = 0.0
    avg_compute_time_sec: float = 0.0
    avg_coordinator_wait_total_time_sec: float = 0.0
    avg_coordinator_pending_polls: float = 0.0
    last_runtime_metrics_update_ms: int = 0


class CoordinatorStore:
    def __init__(self) -> None:
        self._lock = threading.RLock()

        self._datasets: Dict[tuple[str, str], DatasetManifest] = {}
        self._jobs: Dict[str, JobState] = {}
        self._planned_batches: Dict[str, List[BatchSpec]] = {}
        self._tasks: Dict[str, TaskState] = {}
        self._tasks_by_batch_id: Dict[str, str] = {}
        self._cache_entries: Dict[str, CacheEntry] = {}
        self._batch_handles: Dict[str, BatchHandle] = {}
        self._workers: Dict[str, WorkerState] = {}
        self._job_metrics: Dict[str, JobMetrics] = {}

    # -------------------------------------------------------------------------
    # Dataset management
    # -------------------------------------------------------------------------

    def register_dataset(self, manifest: DatasetManifest) -> None:
        with self._lock:
            key = (manifest.dataset_id, manifest.dataset_version)
            self._datasets[key] = manifest

    def get_dataset(self, dataset_id: str, dataset_version: str) -> DatasetManifest:
        with self._lock:
            key = (dataset_id, dataset_version)
            if key not in self._datasets:
                raise KeyError(f"unknown dataset {dataset_id}:{dataset_version}")
            return self._datasets[key]

    # -------------------------------------------------------------------------
    # Job management
    # -------------------------------------------------------------------------

    def open_job(self, job: JobState) -> None:
        with self._lock:
            if job.job_id in self._jobs:
                raise ValueError(f"job already exists: {job.job_id}")
            self._jobs[job.job_id] = job
            self._planned_batches[job.job_id] = []
            self._job_metrics[job.job_id] = JobMetrics()

    def get_job(self, job_id: str) -> JobState:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job: {job_id}")
            return self._jobs[job_id]

    def list_jobs(self) -> List[JobState]:
        with self._lock:
            return list(self._jobs.values())

    def list_active_jobs(self) -> List[JobState]:
        with self._lock:
            return [job for job in self._jobs.values() if job.status == JobStatus.OPEN]

    def is_job_active(self, job_id: str) -> bool:
        with self._lock:
            job = self.get_job(job_id)
            return job.status == JobStatus.OPEN

    def close_job(self, job_id: str, reason: str, status: JobStatus = JobStatus.CANCELLED) -> JobState:
        with self._lock:
            job = self.get_job(job_id)
            if job.status != JobStatus.OPEN:
                return job

            job.status = status
            job.closed_reason = reason

            # Cancel all pending tasks for this job. Running tasks may finish.
            for task_state in self._tasks.values():
                if task_state.task.batch_spec.job_id != job_id:
                    continue
                if task_state.status == TaskStatus.PENDING:
                    task_state.mark_cancelled(f"job closed: {reason}")

            return job

    def get_job_metrics(self, job_id: str) -> JobMetrics:
        with self._lock:
            if job_id not in self._job_metrics:
                raise KeyError(f"unknown job metrics: {job_id}")
            return self._job_metrics[job_id]

    def note_get_next_batch_call(self, job_id: str) -> None:
        with self._lock:
            metrics = self.get_job_metrics(job_id)
            metrics.get_next_batch_calls += 1
            metrics.pending_batch_requests += 1

    def note_batch_handle_served(self, job_id: str, mode: DeliveryMode) -> None:
        with self._lock:
            metrics = self.get_job_metrics(job_id)
            metrics.pending_batch_requests = max(0, metrics.pending_batch_requests - 1)

            if mode == DeliveryMode.CACHE:
                metrics.reusable_hits += 1
            elif mode == DeliveryMode.TRANSIENT:
                metrics.transient_hits += 1
            elif mode == DeliveryMode.PENDING:
                metrics.pending_responses += 1

    def note_materialization_completed(self, job_id: str) -> None:
        with self._lock:
            metrics = self.get_job_metrics(job_id)
            metrics.materializations += 1

    def set_planned_window(self, job_id: str, specs: List[BatchSpec]) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job: {job_id}")
            self._planned_batches[job_id] = list(specs)

    def get_planned_window(self, job_id: str) -> List[BatchSpec]:
        with self._lock:
            if job_id not in self._planned_batches:
                raise KeyError(f"unknown job: {job_id}")
            return list(self._planned_batches[job_id])

    def get_batch_spec(self, job_id: str, batch_index: int) -> Optional[BatchSpec]:
        with self._lock:
            for spec in self._planned_batches.get(job_id, []):
                if spec.batch_index == batch_index:
                    return spec
            return None

    def commit_batch(self, job_id: str, batch_id: str, batch_index: int) -> JobState:
        with self._lock:
            job = self.get_job(job_id)
            job.cursor = job.cursor.advance(batch_id=batch_id, batch_index=batch_index)

            metrics = self.get_job_metrics(job_id)
            metrics.last_commit_at_ms = now_ms()

            return job
    
    def count_ready_or_inflight_from_index(self, job_id: str, start_batch_index: int) -> int:
        with self._lock:
            count = 0
            for spec in self._planned_batches.get(job_id, []):
                if spec.batch_index < start_batch_index:
                    continue
                if self.is_batch_ready(spec.batch_id) or self.is_batch_in_progress(spec.batch_id):
                    count += 1
            return count
        
    def update_job_runtime_metrics(
        self,
        job_id: str,
        *,
        data_bottleneck_percent: float,
        avg_data_time_sec: float,
        avg_compute_time_sec: float,
        avg_coordinator_wait_total_time_sec: float,
        avg_coordinator_pending_polls: float,
    ) -> None:
        with self._lock:
            metrics = self.get_job_metrics(job_id)
            metrics.data_bottleneck_percent = float(data_bottleneck_percent)
            metrics.avg_data_time_sec = float(avg_data_time_sec)
            metrics.avg_compute_time_sec = float(avg_compute_time_sec)
            metrics.avg_coordinator_wait_total_time_sec = float(avg_coordinator_wait_total_time_sec)
            metrics.avg_coordinator_pending_polls = float(avg_coordinator_pending_polls)
            metrics.last_runtime_metrics_update_ms = now_ms()

    # -------------------------------------------------------------------------
    # Worker management
    # -------------------------------------------------------------------------

    def register_worker(
        self,
        worker_id: str,
        hostname: str,
        capabilities: Optional[List[str]] = None,
        metadata: Optional[dict] = None,
    ) -> WorkerState:
        with self._lock:
            state = WorkerState(
                worker_id=worker_id,
                hostname=hostname,
                capabilities=list(capabilities or []),
                metadata=metadata or {},
            )
            self._workers[worker_id] = state
            return state

    def heartbeat_worker(self, worker_id: str) -> WorkerState:
        with self._lock:
            if worker_id not in self._workers:
                raise KeyError(f"unknown worker: {worker_id}")
            worker = self._workers[worker_id]
            worker.touch()
            return worker

    def get_worker(self, worker_id: str) -> WorkerState:
        with self._lock:
            if worker_id not in self._workers:
                raise KeyError(f"unknown worker: {worker_id}")
            return self._workers[worker_id]

    def list_workers(self) -> List[WorkerState]:
        with self._lock:
            return list(self._workers.values())

    # -------------------------------------------------------------------------
    # Task management
    # -------------------------------------------------------------------------

    def create_task(self, task: MaterializationTask) -> TaskState:
        with self._lock:
            if not self.is_job_active(task.batch_spec.job_id):
                state = TaskState(task=task)
                state.mark_cancelled("job is not active")
                return state

            existing = self._tasks_by_batch_id.get(task.batch_spec.batch_id)
            if existing is not None:
                existing_state = self._tasks[existing]

                if existing_state.status in (
                    TaskStatus.PENDING,
                    TaskStatus.RUNNING,
                    TaskStatus.COMPLETED,
                ):
                    return existing_state

                if existing_state.status in (
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                ):
                    del self._tasks_by_batch_id[task.batch_spec.batch_id]

            state = TaskState(task=task)
            self._tasks[task.task_id] = state
            self._tasks_by_batch_id[task.batch_spec.batch_id] = task.task_id

            if task.batch_spec.cache_key not in self._cache_entries:
                self._cache_entries[task.batch_spec.cache_key] = CacheEntry(
                    cache_key=task.batch_spec.cache_key,
                    status=CacheStatus.PENDING,
                    storage_class=task.storage_class,
                    metadata={
                        "batch_id": task.batch_spec.batch_id,
                        "job_id": task.batch_spec.job_id,
                        "batch_index": task.batch_spec.batch_index,
                    },
                )
            else:
                entry = self._cache_entries[task.batch_spec.cache_key]
                if entry.status == CacheStatus.FAILED:
                    entry.status = CacheStatus.PENDING
                    entry.metadata.pop("failure_reason", None)

            return state
    def get_task(self, task_id: str) -> TaskState:
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(f"unknown task: {task_id}")
            return self._tasks[task_id]

    def get_task_for_batch(self, batch_id: str) -> Optional[TaskState]:
        with self._lock:
            task_id = self._tasks_by_batch_id.get(batch_id)
            if task_id is None:
                return None
            return self._tasks[task_id]

    def list_pending_tasks(self) -> List[TaskState]:
        with self._lock:
            return [t for t in self._tasks.values() if t.status == TaskStatus.PENDING]

    def assign_task_to_worker(self, task_id: str, worker_id: str) -> TaskState:
        with self._lock:
            task_state = self.get_task(task_id)
            worker = self.get_worker(worker_id)

            if task_state.status != TaskStatus.PENDING:
                return task_state

            if not self.is_job_active(task_state.task.batch_spec.job_id):
                task_state.mark_cancelled("job closed before assignment")
                return task_state

            task_state.mark_running(worker_id)
            worker.active_task_ids.add(task_id)
            return task_state

    def complete_task(
        self,
        task_id: str,
        *,
        cache_entry: CacheEntry,
        batch_handle: BatchHandle,
    ) -> TaskState:
        with self._lock:
            task_state = self.get_task(task_id)
            task_state.mark_completed()

            if task_state.assigned_worker_id is not None:
                worker = self._workers.get(task_state.assigned_worker_id)
                if worker is not None:
                    worker.active_task_ids.discard(task_id)

            self._cache_entries[cache_entry.cache_key] = cache_entry
            self._batch_handles[task_state.task.batch_spec.batch_id] = batch_handle

            self.note_materialization_completed(task_state.task.batch_spec.job_id)
            return task_state

    def fail_task(self, task_id: str, reason: str) -> TaskState:
        with self._lock:
            task_state = self.get_task(task_id)
            task_state.mark_failed(reason)

            if task_state.assigned_worker_id is not None:
                worker = self._workers.get(task_state.assigned_worker_id)
                if worker is not None:
                    worker.active_task_ids.discard(task_id)

            cache_key = task_state.task.batch_spec.cache_key
            entry = self._cache_entries.get(cache_key)
            if entry is not None:
                entry.status = CacheStatus.FAILED
                entry.metadata["failure_reason"] = reason
            return task_state

    # -------------------------------------------------------------------------
    # Cache / handle metadata
    # -------------------------------------------------------------------------

    def put_cache_entry(self, entry: CacheEntry) -> None:
        with self._lock:
            self._cache_entries[entry.cache_key] = entry

    def get_cache_entry(self, cache_key: str) -> Optional[CacheEntry]:
        with self._lock:
            return self._cache_entries.get(cache_key)

    def touch_cache_entry(self, cache_key: str) -> None:
        with self._lock:
            entry = self._cache_entries.get(cache_key)
            if entry is not None:
                entry.touch()

    def put_batch_handle(self, batch_id: str, handle: BatchHandle) -> None:
        with self._lock:
            self._batch_handles[batch_id] = handle

    def get_batch_handle(self, batch_id: str) -> Optional[BatchHandle]:
        with self._lock:
            return self._batch_handles.get(batch_id)
    
    def delete_cache_entry(self, cache_key: str) -> None:
        with self._lock:
            if cache_key in self._cache_entries:
                del self._cache_entries[cache_key]
    def delete_batch_handle(self, batch_id: str) -> None:
        with self._lock:
            if batch_id in self._batch_handles:
                del self._batch_handles[batch_id]

    # -------------------------------------------------------------------------
    # coordinator convenience lookups
    # -------------------------------------------------------------------------

    def is_batch_ready(self, batch_id: str) -> bool:
        with self._lock:
            handle = self._batch_handles.get(batch_id)
            return handle is not None

    def is_batch_in_progress(self, batch_id: str) -> bool:
        with self._lock:
            task = self.get_task_for_batch(batch_id)
            return task is not None and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING)

    def next_uncommitted_specs(self, job_id: str) -> List[BatchSpec]:
        with self._lock:
            job = self.get_job(job_id)
            return [
                spec
                for spec in self._planned_batches.get(job_id, [])
                if spec.batch_index >= job.cursor.next_batch_index
            ]