from __future__ import annotations

import random
import threading
from dataclasses import dataclass
from typing import Iterable

from batchflow.common.core import (
    Batch,
    Dataset,
    Job,
    Sample,
    now_ms,
    stable_hash,
)


@dataclass(frozen=True)
class EpochPlanKey:
    dataset_id: str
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
    ordered_samples: list[Sample]
    batches: list[list[Sample]]


class BatchCoordinator:
    """
    Builds and caches deterministic epoch batch plans.

    Compatible jobs share:
    - ordered samples
    - batch grouping
    - batch IDs
    - cache keys
    """

    def __init__(self, default_lookahead: int = 32) -> None:
        self.default_lookahead = default_lookahead
        self._epoch_plans: dict[EpochPlanKey, EpochPlan] = {}
        self._lock = threading.RLock()

    def plan_window(
        self,
        *,
        manifest: Dataset,
        job: Job,
    ) -> list[Batch]:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)

        lookahead = max(1, job.lookahead_batches or self.default_lookahead)
        start = max(0, job.cursor.next_batch_index)
        end = min(len(epoch_plan.batches), start + lookahead)

        return [
            self._make_batch_spec(
                job=job,
                samples=epoch_plan.batches[batch_index],
                batch_index=batch_index,
            )
            for batch_index in range(start, end)
        ]

    def plan_range(
        self,
        *,
        manifest: Dataset,
        job: Job,
        start_batch_index: int,
        end_batch_index: int,
    ) -> list[Batch]:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)

        start = max(0, start_batch_index)
        end = min(len(epoch_plan.batches), max(start, end_batch_index))

        return [
            self._make_batch_spec(
                job=job,
                samples=epoch_plan.batches[batch_index],
                batch_index=batch_index,
            )
            for batch_index in range(start, end)
        ]

    def plan_all_for_epoch(
        self,
        *,
        manifest: Dataset,
        job: Job,
    ) -> list[Batch]:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)

        return [
            self._make_batch_spec(
                job=job,
                samples=batch_samples,
                batch_index=batch_index,
            )
            for batch_index, batch_samples in enumerate(epoch_plan.batches)
        ]

    def total_batches_for_job(
        self,
        *,
        manifest: Dataset,
        job: Job,
    ) -> int:
        epoch_plan = self._get_or_build_epoch_plan(manifest=manifest, job=job)
        return len(epoch_plan.batches)

    def _get_or_build_epoch_plan(
        self,
        *,
        manifest: Dataset,
        job: Job,
    ) -> EpochPlan:
        key = self._epoch_plan_key(job)

        with self._lock:
            cached = self._epoch_plans.get(key)
            if cached is not None:
                return cached

        ordered_samples = self._ordered_samples_for_job(
            manifest=manifest,
            job=job,
        )
        batches = self._group_samples(
            ordered_samples,
            batch_size=job.batch_size,
            drop_last=job.drop_last,
        )

        epoch_plan = EpochPlan(
            key=key,
            ordered_samples=ordered_samples,
            batches=batches,
        )

        with self._lock:
            existing = self._epoch_plans.get(key)
            if existing is not None:
                return existing

            self._epoch_plans[key] = epoch_plan
            return epoch_plan

    def _epoch_plan_key(self, job: Job) -> EpochPlanKey:
        return EpochPlanKey(
            dataset_id=job.dataset_id,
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
        manifest: Dataset,
        job: Job,
    ) -> list[Sample]:
        samples = list(manifest.samples)

        if job.shuffle:
            rnd = random.Random(job.seed + job.epoch)
            rnd.shuffle(samples)

        return samples[job.rank :: job.world_size]

    def _group_samples(
        self,
        ordered_samples: list[Sample],
        *,
        batch_size: int,
        drop_last: bool,
    ) -> list[list[Sample]]:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        batches: list[list[Sample]] = []

        for start in range(0, len(ordered_samples), batch_size):
            batch_samples = ordered_samples[start : start + batch_size]

            if len(batch_samples) < batch_size and drop_last:
                break

            if batch_samples:
                batches.append(batch_samples)

        return batches

    def _make_batch_spec(
        self,
        *,
        job: Job,
        samples: list[Sample],
        batch_index: int,
    ) -> Batch:
        transform_seed = self._transform_seed(
            job=job,
            batch_index=batch_index,
            samples=samples,
        )

        batch_id = self._batch_id(
            job=job,
            batch_index=batch_index,
            samples=samples,
            transform_seed=transform_seed,
        )

        return Batch(
            batch_id=batch_id,
            cache_key=batch_id,
            job_id=job.job_id,
            dataset_id=job.dataset_id,
            epoch=job.epoch,
            batch_index=batch_index,
            rank=job.rank,
            world_size=job.world_size,
            batch_size=job.batch_size,
            ordered_samples=samples,
            transform_seed=transform_seed,
            planned_at_ms=now_ms(),
            metadata={
                "coordinator": "shared_epoch_batches",
                "drop_last": str(job.drop_last),
                "shuffle": str(job.shuffle),
                "seed": str(job.seed),
            },
        )

    def _batch_id(
        self,
        *,
        job: Job,
        batch_index: int,
        samples: Iterable[Sample],
        transform_seed: int,
    ) -> str:
        digest = stable_hash(
            [
                "batch-id",
                job.dataset_id,
                job.epoch,
                job.rank,
                job.world_size,
                job.batch_size,
                job.drop_last,
                job.shuffle,
                job.seed,
                batch_index,
                transform_seed,
                tuple(sample.sample_id for sample in samples),
            ]
        )
        return f"batch-{digest[:16]}"

    def _transform_seed(
        self,
        *,
        job: Job,
        batch_index: int,
        samples: Iterable[Sample],
    ) -> int:
        digest = stable_hash(
            [
                "transform-seed",
                job.dataset_id,
                job.epoch,
                job.rank,
                job.world_size,
                job.batch_size,
                job.drop_last,
                job.shuffle,
                job.seed,
                batch_index,
                tuple(sample.sample_id for sample in samples),
            ]
        )

        value = int(digest[:16], 16)
        return value % (2**63 - 1)