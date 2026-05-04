from __future__ import annotations

from dataclasses import replace

from batchflow.common.core import (
    Batch,
    BatchHandle,
    BatchHandleStatus,
    CacheEntry,
    CacheStatus,
    Job,
    MaterializeBatchTask,
    MaterializeBatchTaskStatus,
    StorageClass,
    make_id,
    now_ms,
)
from batchflow.common.payload_formats import PayloadFormat
from batchflow.config.config_types import SchedulerConfig
from batchflow.coordinator.store import CoordinatorStore, MaterializeBatchTaskState


CACHE_RESULT_HIT = "hit"
CACHE_RESULT_IN_FLIGHT = "in_flight"
CACHE_RESULT_MISS = "miss"
CACHE_RESULT_FAILED = "failed"

_HANDLE_FIELD_METADATA_KEYS = {
    "fetch_host",
    "fetch_port",
    "fetch_key",
    "payload_format",
    "dataset_format",
}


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
            return self._with_cache_result(
                handle,
                cache_result=CACHE_RESULT_HIT,
            )

        task_state = store.get_task_for_batch(batch.batch_id)

        if task_state is not None:
            if task_state.status in (
                MaterializeBatchTaskStatus.PENDING,
                MaterializeBatchTaskStatus.RUNNING,
            ):
                return self._pending_handle(
                    batch,
                    store=store,
                    cache_result=CACHE_RESULT_IN_FLIGHT,
                    metadata={
                        "task_id": task_state.task.task_id,
                    },
                )

            if task_state.status in (
                MaterializeBatchTaskStatus.FAILED,
                MaterializeBatchTaskStatus.CANCELLED,
            ):
                return self._failed_handle(
                    batch,
                    store=store,
                    cache_result=CACHE_RESULT_FAILED,
                    reason=(
                        task_state.failure_reason
                        or f"task status={task_state.status.value}"
                    ),
                    metadata={
                        "task_id": task_state.task.task_id,
                    },
                )

        entry = store.get_cache_entry(batch.cache_key)

        if entry is not None and entry.status == CacheStatus.FAILED:
            return self._failed_handle(
                batch,
                store=store,
                cache_result=CACHE_RESULT_FAILED,
                reason=str(
                    entry.metadata.get(
                        "failure_reason",
                        "cache entry failed",
                    )
                ),
            )

        return self._pending_handle(
            batch,
            store=store,
            cache_result=CACHE_RESULT_MISS,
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
        dataset = store.get_dataset(batch.dataset_id)

        return MaterializeBatchTask(
            task_id=make_id("task"),
            batch=batch,
            job_id=job.job_id,
            priority=priority,
            storage_class=storage_class,
            payload_format=dataset.payload_format,
            dataset_format=dataset.dataset_format,
            created_at_ms=now_ms(),
            metadata={},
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
            metrics = store.get_job_metrics(task.job_id)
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
        store: CoordinatorStore,
    ) -> BatchHandle:
        dataset = store.get_dataset(batch.dataset_id)

        metadata = {
            "cache_result": CACHE_RESULT_HIT,
            "worker_id": entry.worker_id or "",
            "storage_class": entry.storage_class.value,
        }

        metadata.update(
            {
                str(key): str(value)
                for key, value in entry.metadata.items()
                if key not in _HANDLE_FIELD_METADATA_KEYS
            }
        )

        payload_format = _payload_format_from_entry(
            entry,
            default=dataset.payload_format,
        )

        return BatchHandle(
            batch_id=batch.batch_id,
            cache_key=entry.cache_key,
            status=BatchHandleStatus.READY,
            fetch_host=str(entry.metadata.get("fetch_host", "")),
            fetch_port=_int_metadata(entry.metadata, "fetch_port", default=0),
            fetch_key=str(entry.metadata.get("fetch_key", batch.batch_id)),
            payload_format=payload_format,
            dataset_format=dataset.dataset_format,
            location=entry.location or "",
            expires_at_ms=entry.expires_at_ms,
            metadata=metadata,
        )

    def _pending_handle(
        self,
        batch: Batch,
        *,
        store: CoordinatorStore,
        cache_result: str,
        metadata: dict[str, str] | None = None,
    ) -> BatchHandle:
        dataset = store.get_dataset(batch.dataset_id)

        handle_metadata = {
            "cache_result": cache_result,
        }
        handle_metadata.update(metadata or {})

        return BatchHandle(
            batch_id=batch.batch_id,
            cache_key=batch.cache_key,
            status=BatchHandleStatus.PENDING,
            payload_format=dataset.payload_format,
            dataset_format=dataset.dataset_format,
            metadata=handle_metadata,
        )

    def _failed_handle(
        self,
        batch: Batch,
        *,
        store: CoordinatorStore,
        cache_result: str,
        reason: str,
        metadata: dict[str, str] | None = None,
    ) -> BatchHandle:
        dataset = store.get_dataset(batch.dataset_id)

        handle_metadata = {
            "cache_result": cache_result,
            "reason": reason,
        }
        handle_metadata.update(metadata or {})

        return BatchHandle(
            batch_id=batch.batch_id,
            cache_key=batch.cache_key,
            status=BatchHandleStatus.FAILED,
            payload_format=dataset.payload_format,
            dataset_format=dataset.dataset_format,
            metadata=handle_metadata,
        )

    def _with_cache_result(
        self,
        handle: BatchHandle,
        *,
        cache_result: str,
    ) -> BatchHandle:
        metadata = dict(handle.metadata or {})
        metadata["cache_result"] = cache_result

        return replace(
            handle,
            metadata=metadata,
        )


def _payload_format_from_entry(
    entry: CacheEntry,
    *,
    default: PayloadFormat,
) -> PayloadFormat:
    raw_value = entry.metadata.get("payload_format")

    if raw_value is None or raw_value == "":
        return default

    if isinstance(raw_value, PayloadFormat):
        return raw_value

    return PayloadFormat(str(raw_value))


def _int_metadata(
    metadata: dict[str, object],
    key: str,
    *,
    default: int,
) -> int:
    value = metadata.get(key)

    if value is None or value == "":
        return default

    return int(value)