from __future__ import annotations

import random
import threading
from dataclasses import dataclass
from typing import Iterable, List

from batchflow.common.models import (
    BatchSpec,
    DatasetManifest,
    JobState,
    SampleRef,
    now_ms,
    stable_hash,
)


@dataclass(frozen=True)
class EpochPlanKey:
    dataset_id: str
    dataset_version: str
    pipeline_id: str
    pipeline_version: str
    epoch: int
    rank: int
    world_size: int
    batch_size: int
    drop_last: bool
    shuffle: bool
    seed: int


@dataclass
class EpochPlan:
    key: EpochPlanKey
    ordered_samples: List[SampleRef]
    batch_groups: List[List[SampleRef]]


class RollingBatchcoordinator:
    """
    Rolling coordinator with cached per-epoch batch grouping.

    Compared with the earlier version, this coordinator avoids rebuilding:
    - ordered sample list
    - batch groups

    on every plan_window() call.

    Instead:
    - build epoch plan once per (dataset/job-shape/epoch)
    - slice the already prepared batch_groups for the rolling window
    """

    def __init__(self, lookahead_default: int = 32) -> None:
        self.lookahead_default = lookahead_default
        self._epoch_plans: dict[EpochPlanKey, EpochPlan] = {}
        self._lock = threading.RLock()

    def plan_window(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[BatchSpec]:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)

        lookahead = max(1, job.lookahead_batches or self.lookahead_default)
        start = max(0, job.cursor.next_batch_index)
        end = min(len(epoch_plan.batch_groups), start + lookahead)

        return [
            self._make_batch_spec(
                job=job,
                samples=epoch_plan.batch_groups[batch_index],
                batch_index=batch_index,
            )
            for batch_index in range(start, end)
        ]

    def plan_range(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
        start_batch_index: int,
        end_batch_index: int,
    ) -> List[BatchSpec]:
        """
        Plan only a specific batch-index range using the cached epoch plan.
        """
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)

        start = max(0, start_batch_index)
        end = min(len(epoch_plan.batch_groups), max(start, end_batch_index))

        return [
            self._make_batch_spec(
                job=job,
                samples=epoch_plan.batch_groups[batch_index],
                batch_index=batch_index,
            )
            for batch_index in range(start, end)
        ]

    def plan_all_for_epoch(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[BatchSpec]:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)

        return [
            self._make_batch_spec(job=job, samples=group, batch_index=batch_index)
            for batch_index, group in enumerate(epoch_plan.batch_groups)
        ]

    def total_batches_for_job(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> int:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)
        return len(epoch_plan.batch_groups)

    def invalidate_job_epoch_plan(
        self,
        *,
        job: JobState,
    ) -> None:
        key = self._epoch_plan_key(job)
        with self._lock:
            self._epoch_plans.pop(key, None)

    def _get_or_build_epoch_plan(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> EpochPlan:
        key = self._epoch_plan_key(job)

        with self._lock:
            cached = self._epoch_plans.get(key)
            if cached is not None:
                return cached

        ordered_samples = self._ordered_samples_for_job(manifest=manifest, job=job)
        batch_groups = self._group_samples(
            ordered_samples,
            batch_size=job.batch_size,
            drop_last=job.drop_last,
        )

        epoch_plan = EpochPlan(
            key=key,
            ordered_samples=ordered_samples,
            batch_groups=batch_groups,
        )

        with self._lock:
            existing = self._epoch_plans.get(key)
            if existing is not None:
                return existing
            self._epoch_plans[key] = epoch_plan

        return epoch_plan

    def _epoch_plan_key(self, job: JobState) -> EpochPlanKey:
        return EpochPlanKey(
            dataset_id=job.dataset_id,
            dataset_version=job.dataset_version,
            pipeline_id=job.pipeline_id,
            pipeline_version=job.pipeline_version,
            epoch=job.epoch,
            rank=job.rank,
            world_size=job.world_size,
            batch_size=job.batch_size,
            drop_last=job.drop_last,
            shuffle=job.shuffle,
            seed=job.seed,
        )

    def _ordered_samples_for_job(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[SampleRef]:
        samples = list(manifest.samples)

        if job.shuffle:
            rnd = random.Random(job.seed + job.epoch)
            rnd.shuffle(samples)

        samples = samples[job.rank :: job.world_size]
        return samples

    def _group_samples(
        self,
        ordered_samples: List[SampleRef],
        *,
        batch_size: int,
        drop_last: bool,
    ) -> List[List[SampleRef]]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        groups: List[List[SampleRef]] = []
        for start in range(0, len(ordered_samples), batch_size):
            group = ordered_samples[start : start + batch_size]
            if len(group) < batch_size and drop_last:
                break
            if group:
                groups.append(group)
        return groups

    def _make_batch_spec(
        self,
        *,
        job: JobState,
        samples: List[SampleRef],
        batch_index: int,
    ) -> BatchSpec:
        transform_seed = self._transform_seed(
            job=job,
            batch_index=batch_index,
            samples=samples,
        )
        cache_key = self._cache_key(
            job=job,
            batch_index=batch_index,
            samples=samples,
            transform_seed=transform_seed,
        )
        batch_id = f"{job.job_id}_epoch{job.epoch}_rank{job.rank}_batch{batch_index}"

        return BatchSpec(
            batch_id=batch_id,
            cache_key=cache_key,
            job_id=job.job_id,
            dataset_id=job.dataset_id,
            dataset_version=job.dataset_version,
            pipeline_id=job.pipeline_id,
            pipeline_version=job.pipeline_version,
            epoch=job.epoch,
            batch_index=batch_index,
            rank=job.rank,
            world_size=job.world_size,
            batch_size=job.batch_size,
            ordered_samples=samples,
            transform_seed=transform_seed,
            planned_at_ms=now_ms(),
            metadata={
                "coordinator": "rolling_cached",
                "drop_last": job.drop_last,
                "shuffle": job.shuffle,
            },
        )

    def _transform_seed(
        self,
        *,
        job: JobState,
        batch_index: int,
        samples: Iterable[SampleRef],
    ) -> int:
        """
        Derive a transform seed that is stable across compatible jobs.

        Compatible jobs should get identical transform seeds so that
        materialized batches can be reused across jobs within an epoch.

        Intentionally excludes:
        - job.job_id

        Intentionally includes:
        - dataset identity
        - pipeline identity
        - epoch / distributed layout
        - batch shape semantics
        - sample ids
        - seed
        """
        digest = stable_hash(
            [
                "transform-seed",
                job.dataset_id,
                job.dataset_version,
                job.pipeline_id,
                job.pipeline_version,
                job.epoch,
                job.rank,
                job.world_size,
                job.batch_size,
                job.drop_last,
                job.shuffle,
                batch_index,
                tuple(sample.sample_id for sample in samples),
                job.seed,
            ]
        )
        value = int(digest[:16], 16)
        return value % (2**63 - 1)

    def _cache_key(
        self,
        *,
        job: JobState,
        batch_index: int,
        samples: Iterable[SampleRef],
        transform_seed: int,
    ) -> str:
        """
        Cache key should identify reusable materialized content, not the consumer job.

        Intentionally excludes:
        - job.job_id
        """
        digest = stable_hash(
            [
                "cache-key",
                job.dataset_id,
                job.dataset_version,
                job.pipeline_id,
                job.pipeline_version,
                job.epoch,
                job.rank,
                job.world_size,
                job.batch_size,
                job.drop_last,
                job.shuffle,
                batch_index,
                transform_seed,
                tuple(sample.sample_id for sample in samples),
            ]
        )
        return digest