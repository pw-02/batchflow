from __future__ import annotations

from batchflow.common.core import (
    Batch,
    BatchHandle,
    CacheEntry,
    CacheStatus,
    DeliveryMode,
    Job,
    MaterializeBatchTask,
    MaterializeBatchTaskStatus,
    StorageClass,
    make_id,
    now_ms,
)
from batchflow.config.config_types import SchedulerConfig
from batchflow.coordinator.store import CoordinatorStore, MaterializeBatchTaskState


class BatchflowScheduler:
    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()

    def compute_job_urgency(self, job: Job, store: CoordinatorStore) -> float:
        ready_ahead = store.count_ready_or_inflight_from_index(
            job.job_id,
            epoch=job.progress.epoch,
            start_batch_index=job.progress.next_batch_index,
        )

        deficit = max(0, self.config.target_ready_batches - ready_ahead)
        metrics = store.get_job_metrics(job.job_id)

        if metrics.last_commit_at_ms is None:
            stall_seconds = 1.0
        else:
            stall_seconds = max(
                0.0,
                (now_ms() - metrics.last_commit_at_ms) / 1000.0,
            )

        return (
            2.0 * float(deficit)
            + min(stall_seconds, 10.0)
            + 1.5 * float(metrics.pending_batch_requests)
        )

    def score_batch(
        self,
        batch: Batch,
        *,
        job: Job,
        store: CoordinatorStore,
    ) -> float:
        urgency = self.compute_job_urgency(job, store)

        distance = max(
            0,
            batch.batch_index - job.progress.next_batch_index,
        )
        proximity = 1.0 / (1.0 + distance)

        cache_entry = store.get_cache_entry(batch.cache_key)
        is_cached = (
            cache_entry is not None
            and cache_entry.status == CacheStatus.AVAILABLE
        )

        ready_bonus = self.config.ready_cache_bonus if is_cached else 0.0
        reuse_bonus = self.estimate_reuse_potential(batch, store)
        materialization_cost = self.estimate_materialization_cost(batch)

        return (
            ready_bonus
            + self.config.job_urgency_weight * urgency
            + self.config.batch_proximity_weight * proximity
            + self.config.reuse_weight * reuse_bonus
            + self.config.materialization_cost_weight * materialization_cost
        )

    def estimate_reuse_potential(
        self,
        batch: Batch,
        store: CoordinatorStore,
    ) -> float:
        compatible_jobs = 0

        for job in store.list_active_jobs():
            if (
                job.dataset_id == batch.dataset_id
                and job.progress.epoch == batch.epoch
            ):
                compatible_jobs += 1

        return float(max(0, compatible_jobs - 1))

    def estimate_materialization_cost(self, batch: Batch) -> float:
        return float(batch.batch_size)

    def choose_next_batch_for_job(
        self,
        job_id: str,
        store: CoordinatorStore,
    ) -> Batch | None:
        if not store.is_job_active(job_id):
            return None

        job = store.get_job(job_id)
        candidates = store.next_uncommitted_batches(job_id)

        if not candidates:
            return None

        window = candidates[: max(1, self.config.candidate_window_size)]

        scored = [
            (self.score_batch(batch, job=job, store=store), batch)
            for batch in window
        ]
        scored.sort(key=lambda item: item[0], reverse=True)

        return scored[0][1]

    def resolve_batch_handle(
        self,
        batch: Batch,
        store: CoordinatorStore,
    ) -> BatchHandle:
        handle = store.get_batch_handle(batch.batch_id)
        if handle is not None:
            return handle

        task_state = store.get_task_for_batch(batch.batch_id)
        if task_state is not None:
            if task_state.status in (
                MaterializeBatchTaskStatus.PENDING,
                MaterializeBatchTaskStatus.RUNNING,
            ):
                return BatchHandle(
                    batch_id=batch.batch_id,
                    cache_key=batch.cache_key,
                    delivery_mode=DeliveryMode.PENDING,
                    location="",
                    metadata={"task_id": task_state.task.task_id},
                )

            if task_state.status in (
                MaterializeBatchTaskStatus.FAILED,
                MaterializeBatchTaskStatus.CANCELLED,
            ):
                return BatchHandle(
                    batch_id=batch.batch_id,
                    cache_key=batch.cache_key,
                    delivery_mode=DeliveryMode.FAILED,
                    location="",
                    metadata={
                        "task_id": task_state.task.task_id,
                        "reason": task_state.failure_reason
                        or f"task status={task_state.status.value}",
                    },
                )

        entry = store.get_cache_entry(batch.cache_key)
        if entry is not None and entry.status == CacheStatus.FAILED:
            return BatchHandle(
                batch_id=batch.batch_id,
                cache_key=batch.cache_key,
                delivery_mode=DeliveryMode.FAILED,
                location="",
                metadata={
                    "reason": str(
                        entry.metadata.get(
                            "failure_reason",
                            "cache entry failed",
                        )
                    ),
                },
            )

        return BatchHandle(
            batch_id=batch.batch_id,
            cache_key=batch.cache_key,
            delivery_mode=DeliveryMode.PENDING,
            location="",
            metadata={},
        )

    def should_materialize(
        self,
        batch: Batch,
        store: CoordinatorStore,
    ) -> bool:
        if store.is_batch_ready(batch.batch_id):
            return False

        if store.is_batch_in_progress(batch.batch_id):
            return False

        return True

    def choose_storage_class(
        self,
        batch: Batch,
        store: CoordinatorStore,
    ) -> StorageClass:
        reuse = self.estimate_reuse_potential(batch, store)
        cost = self.estimate_materialization_cost(batch)

        if reuse >= self.config.reuse_threshold:
            return StorageClass.REUSABLE

        if cost >= self.config.cache_cost_threshold and reuse > 0:
            return StorageClass.REUSABLE

        return StorageClass.TRANSIENT

    def build_task(
        self,
        batch: Batch,
        *,
        job: Job,
        store: CoordinatorStore,
    ) -> MaterializeBatchTask:
        priority = self.score_batch(batch, job=job, store=store)
        storage_class = self.choose_storage_class(batch, store)

        return MaterializeBatchTask(
            task_id=make_id("task"),
            batch=batch,
            priority=priority,
            storage_class=storage_class,
            created_at_ms=now_ms(),
            metadata={"job_id": job.job_id},
        )

    def score_pending_task(
        self,
        task_state: MaterializeBatchTaskState,
        store: CoordinatorStore,
    ) -> float:
        task = task_state.task

        if self.config.scheduling_strategy == "fifo":
            return -float(task.created_at_ms)

        base_score = float(task.priority)

        if self.config.scheduling_strategy == "adaptive":
            return base_score

        if self.config.scheduling_strategy == "trainer_feedback":
            job_id = str(task.metadata.get("job_id", ""))
            if not job_id:
                return base_score

            metrics = store.get_job_metrics(job_id)
            return (
                base_score
                + self.config.trainer_bottleneck_weight
                * float(metrics.data_bottleneck_percent)
            )

        raise ValueError(
            f"unknown scheduling_strategy={self.config.scheduling_strategy}"
        )

    def choose_next_task_for_worker(
        self,
        worker_id: str,
        store: CoordinatorStore,
    ) -> MaterializeBatchTaskState | None:
        pending = store.list_pending_tasks()

        if not pending:
            return None

        pending.sort(
            key=lambda task_state: self.score_pending_task(task_state, store),
            reverse=True,
        )

        return pending[0]

    def build_ready_handle(
        self,
        *,
        batch: Batch,
        entry: CacheEntry,
    ) -> BatchHandle:
        mode = (
            DeliveryMode.CACHE
            if entry.storage_class == StorageClass.REUSABLE
            else DeliveryMode.FRESH
        )

        metadata = {
            "worker_id": entry.worker_id or "",
            "storage_class": entry.storage_class.value,
        }
        metadata.update({str(k): str(v) for k, v in entry.metadata.items()})

        return BatchHandle(
            batch_id=batch.batch_id,
            cache_key=entry.cache_key,
            delivery_mode=mode,
            location=entry.location or "",
            expires_at_ms=entry.expires_at_ms,
            metadata=metadata,
        )