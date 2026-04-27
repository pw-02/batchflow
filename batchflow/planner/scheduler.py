from __future__ import annotations

from dataclasses import dataclass

from batchflow.common.models import (
    BatchHandle,
    BatchSpec,
    CacheEntry,
    CacheStatus,
    DeliveryMode,
    JobState,
    MaterializationTask,
    StorageClass,
    make_id,
    now_ms,
)
from batchflow.coordinator.store import coordinatorStore, TaskState, TaskStatus


@dataclass
class SchedulerConfig:
    lookahead_candidate_window: int = 8
    transient_default_ttl_seconds: int = 120

    urgency_weight: float = 8.0
    proximity_weight: float = 4.0
    reuse_weight: float = 3.0
    cost_weight: float = 2.0
    size_weight: float = 1.0
    ready_bonus: float = 100.0

    default_materialization_cost: float = 1.0
    default_batch_size_penalty: float = 1.0

    reusable_reuse_threshold: float = 1.5
    reusable_cost_threshold: float = 1.0
    ready_ahead_target: int = 4

    # Modes:
    # - fifo_static: simple baseline
    # - coordinator_adaptive: existing coordinator/store-signal-driven behavior
    # - trainer_feedback: coordinator_adaptive + trainer runtime feedback
    scheduling_mode: str = "coordinator_adaptive"
    trainer_feedback_weight: float = 0.5

class BatchflowScheduler:
    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()

    # -------------------------------------------------------------------------
    # scoring / planning helpers
    # -------------------------------------------------------------------------

    def compute_job_urgency(self, job: JobState, store: coordinatorStore) -> float:
        next_batch_index = job.cursor.next_batch_index
        planned = store.get_planned_window(job.job_id)

        ready_ahead = 0
        for spec in planned:
            if spec.batch_index < next_batch_index:
                continue
            if store.is_batch_ready(spec.batch_id):
                ready_ahead += 1
            elif store.is_batch_in_progress(spec.batch_id):
                ready_ahead += 1

        deficit = max(0, self.config.ready_ahead_target - ready_ahead)

        metrics = store.get_job_metrics(job.job_id)
        now = now_ms()

        if metrics.last_commit_at_ms is None:
            stall_seconds = 1.0
        else:
            stall_seconds = max(0.0, (now - metrics.last_commit_at_ms) / 1000.0)

        stall_component = min(stall_seconds, 10.0)
        pending_component = float(metrics.pending_batch_requests)

        urgency = (
            2.0 * float(deficit)
            + 1.0 * stall_component
            + 1.5 * pending_component
        )
        return urgency

    def score_batch(self, spec: BatchSpec, job: JobState, store: coordinatorStore) -> float:
        urgency = self.compute_job_urgency(job, store)

        distance = max(0, spec.batch_index - job.cursor.next_batch_index)
        proximity = 1.0 / (1.0 + distance)

        exact_entry = store.get_cache_entry(spec.cache_key)
        exact_ready = exact_entry is not None and exact_entry.status == CacheStatus.READY

        ready_bonus = self.config.ready_bonus if exact_ready else 0.0
        reuse_bonus = self.estimate_reuse_potential(spec, store)
        materialization_cost = self.estimate_materialization_cost(spec, store)
        size_penalty = self.estimate_size_penalty(spec)

        score = (
            ready_bonus
            + self.config.urgency_weight * urgency
            + self.config.proximity_weight * proximity
            + self.config.reuse_weight * reuse_bonus
            + self.config.cost_weight * materialization_cost
            - self.config.size_weight * size_penalty
        )
        return score

    def estimate_reuse_potential(self, spec: BatchSpec, store: coordinatorStore) -> float:
        compatible_jobs = 0
        for job in store.list_active_jobs():
            if job.job_id == spec.job_id:
                continue
            if (
                job.dataset_id == spec.dataset_id
                and job.dataset_version == spec.dataset_version
                and job.pipeline_id == spec.pipeline_id
                and job.pipeline_version == spec.pipeline_version
                and job.batch_size == spec.batch_size
                and job.epoch == spec.epoch
            ):
                compatible_jobs += 1
        return float(compatible_jobs)

    def estimate_materialization_cost(self, spec: BatchSpec, store: coordinatorStore) -> float:
        return self.config.default_materialization_cost * float(spec.batch_size)

    def estimate_size_penalty(self, spec: BatchSpec) -> float:
        return self.config.default_batch_size_penalty * float(spec.batch_size)

    def choose_next_batch_for_job(self, job_id: str, store: coordinatorStore) -> BatchSpec | None:
        """
        Background planning helper:
        choose the best next candidate batch for a single job.
        """
        if not store.is_job_active(job_id):
            return None

        job = store.get_job(job_id)
        candidates = store.next_uncommitted_specs(job_id)
        if not candidates:
            return None

        window = candidates[: max(1, self.config.lookahead_candidate_window)]
        scored = [(self.score_batch(spec, job, store), spec) for spec in window]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    # -------------------------------------------------------------------------
    # hot-path lookup only
    # -------------------------------------------------------------------------

    def resolve_batch_handle(self, spec: BatchSpec, store: coordinatorStore) -> BatchHandle:
        """
        Pure lookup only. No side effects, no task creation.
        """
        handle = store.get_batch_handle(spec.batch_id)
        if handle is not None:
            return handle

        task = store.get_task_for_batch(spec.batch_id)
        if task is not None:
            if task.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                return BatchHandle(
                    batch_id=spec.batch_id,
                    cache_key=spec.cache_key,
                    delivery_mode=DeliveryMode.PENDING,
                    location="",
                    metadata={"task_id": task.task.task_id},
                )

            if task.status in (TaskStatus.FAILED, TaskStatus.CANCELLED):
                return BatchHandle(
                    batch_id=spec.batch_id,
                    cache_key=spec.cache_key,
                    delivery_mode=DeliveryMode.FAILED,
                    location="",
                    metadata={
                        "task_id": task.task.task_id,
                        "reason": task.failure_reason or f"task status={task.status.value}",
                    },
                )

        entry = store.get_cache_entry(spec.cache_key)
        if entry is not None and entry.status == CacheStatus.FAILED:
            return BatchHandle(
                batch_id=spec.batch_id,
                cache_key=spec.cache_key,
                delivery_mode=DeliveryMode.FAILED,
                location="",
                metadata={
                    "reason": str(entry.metadata.get("failure_reason", "cache entry failed")),
                },
            )

        return BatchHandle(
            batch_id=spec.batch_id,
            cache_key=spec.cache_key,
            delivery_mode=DeliveryMode.PENDING,
            location="",
            metadata={},
        )

    # -------------------------------------------------------------------------
    # materialization policy
    # -------------------------------------------------------------------------

    def should_materialize(self, spec: BatchSpec, store: coordinatorStore) -> bool:
        if not store.is_job_active(spec.job_id):
            return False
        if store.is_batch_ready(spec.batch_id):
            return False
        if store.is_batch_in_progress(spec.batch_id):
            return False
        return True

    def choose_storage_class(self, spec: BatchSpec, store: coordinatorStore) -> StorageClass:
        reuse = self.estimate_reuse_potential(spec, store)
        cost = self.estimate_materialization_cost(spec, store)

        if reuse >= self.config.reusable_reuse_threshold:
            return StorageClass.REUSABLE

        if cost >= self.config.reusable_cost_threshold and reuse > 0:
            return StorageClass.REUSABLE

        return StorageClass.TRANSIENT

    def build_task(self, spec: BatchSpec, store: coordinatorStore) -> MaterializationTask:
        job = store.get_job(spec.job_id)
        priority = self.score_batch(spec, job, store)
        storage_class = self.choose_storage_class(spec, store)

        return MaterializationTask(
            task_id=make_id("task"),
            batch_spec=spec,
            priority=priority,
            storage_class=storage_class,
            created_at_ms=now_ms(),
            metadata={},
        )

    # -------------------------------------------------------------------------
    # worker task assignment
    # -------------------------------------------------------------------------

    def score_pending_task(self, task_state: TaskState, store: coordinatorStore) -> float:
        """
        Final worker-assignment score for an already-created pending task.
        """
        task = task_state.task

        if self.config.scheduling_mode == "fifo_static":
            # True simple baseline: oldest task first.
            # Higher score = better, so use negative created_at_ms.
            return -float(task.created_at_ms)

        base_score = float(task.priority)

        if self.config.scheduling_mode == "coordinator_adaptive":
            return base_score

        if self.config.scheduling_mode == "trainer_feedback":
            metrics = store.get_job_metrics(task.batch_spec.job_id)
            data_bottleneck_percent = float(
                getattr(metrics, "data_bottleneck_percent", 0.0)
            )
            return base_score + self.config.trainer_feedback_weight * data_bottleneck_percent

        raise ValueError(f"unknown scheduling_mode={self.config.scheduling_mode}")

    def choose_next_task_for_worker(self, worker_id: str, store: coordinatorStore) -> TaskState | None:
        """
        Only return already-created pending tasks.
        Task creation is handled elsewhere by the coordinator maintainer.
        """
        pending = store.list_pending_tasks()
        if not pending:
            return None

        pending = [
            t for t in pending
            if store.is_job_active(t.task.batch_spec.job_id)
        ]
        if not pending:
            return None

        pending = sorted(
            pending,
            key=lambda t: self.score_pending_task(t, store),
            reverse=True,
        )
        return pending[0]

    # -------------------------------------------------------------------------
    # cache -> ready handle
    # -------------------------------------------------------------------------

    def build_ready_handle(
        self,
        *,
        spec: BatchSpec,
        entry: CacheEntry,
    ) -> BatchHandle:
        mode = (
            DeliveryMode.CACHE
            if entry.storage_class == StorageClass.REUSABLE
            else DeliveryMode.TRANSIENT
        )

        metadata = {
            "worker_id": entry.worker_id or "",
            "storage_class": entry.storage_class.value,
        }
        metadata.update({str(k): str(v) for k, v in entry.metadata.items()})

        return BatchHandle(
            batch_id=spec.batch_id,
            cache_key=entry.cache_key,
            delivery_mode=mode,
            location=entry.location or "",
            expires_at_ms=entry.expires_at_ms,
            metadata=metadata,
        )