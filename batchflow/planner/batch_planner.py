from __future__ import annotations

import random
from typing import Iterable, List

from batchflow.common.models import (
    BatchSpec,
    DatasetManifest,
    JobState,
    SampleRef,
    make_id,
    now_ms,
    stable_hash,
)


class RollingBatchPlanner:
    """
    Planner for turning a DatasetManifest + JobState into future BatchSpecs.

    This first version is intentionally simple:
    - it creates a deterministic per-epoch ordering
    - partitions samples across ranks via striding
    - batches them into a rolling lookahead window
    """

    def __init__(self, lookahead_default: int = 32) -> None:
        self.lookahead_default = lookahead_default

    def plan_window(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[BatchSpec]:
        ordered_samples = self._ordered_samples_for_job(manifest=manifest, job=job)
        batch_groups = self._group_samples(
            ordered_samples,
            batch_size=job.batch_size,
            drop_last=job.drop_last,
        )

        lookahead = max(1, job.lookahead_batches or self.lookahead_default)
        start = max(0, job.cursor.next_batch_index)
        end = min(len(batch_groups), start + lookahead)

        specs: List[BatchSpec] = []
        for batch_index in range(start, end):
            group = batch_groups[batch_index]
            specs.append(self._make_batch_spec(job=job, samples=group, batch_index=batch_index))

        return specs

    def plan_all_for_epoch(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[BatchSpec]:
        ordered_samples = self._ordered_samples_for_job(manifest=manifest, job=job)
        batch_groups = self._group_samples(
            ordered_samples,
            batch_size=job.batch_size,
            drop_last=job.drop_last,
        )

        return [
            self._make_batch_spec(job=job, samples=group, batch_index=batch_index)
            for batch_index, group in enumerate(batch_groups)
        ]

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
        transform_seed = self._transform_seed(job=job, batch_index=batch_index, samples=samples)
        cache_key = self._cache_key(job=job, batch_index=batch_index, samples=samples, transform_seed=transform_seed)
        # batch_id = f"{job.job_id}:epoch{job.epoch}:rank{job.rank}:batch{batch_index}"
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
                "planner": "rolling",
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
        digest = stable_hash(
            [
                "transform-seed",
                job.job_id,
                job.dataset_id,
                job.dataset_version,
                job.pipeline_id,
                job.pipeline_version,
                job.epoch,
                job.rank,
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
        return stable_hash(
            [
                "batch-cache-key",
                job.dataset_id,
                job.dataset_version,
                job.pipeline_id,
                job.pipeline_version,
                job.batch_size,
                job.drop_last,
                job.epoch,
                job.rank,
                tuple(sample.sample_id for sample in samples),
                transform_seed,
            ]
        )

