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

    Later versions can replace this with:
    - shard/range planning
    - weighted sampling
    - curriculum learning
    - dynamic candidate windows
    """

    def __init__(self, lookahead_default: int = 32) -> None:
        self.lookahead_default = lookahead_default

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def plan_window(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[BatchSpec]:
        """
        Produce the next rolling window of future BatchSpecs for a job.

        Planning starts from job.cursor.next_batch_index and emits at most
        job.lookahead_batches BatchSpecs.
        """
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
        """
        Produce all BatchSpecs for the job's current epoch.
        Useful for debugging and offline inspection.
        """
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

    # -------------------------------------------------------------------------
    # Internal planning logic
    # -------------------------------------------------------------------------

    def _ordered_samples_for_job(
        self,
        *,
        manifest: DatasetManifest,
        job: JobState,
    ) -> List[SampleRef]:
        """
        Construct the deterministic sample ordering for a job.

        Current policy:
        1. start from all samples in the manifest
        2. optionally shuffle deterministically by (seed + epoch)
        3. partition across ranks via striding

        This gives a stable, simple baseline.
        """
        samples = list(manifest.samples)

        if job.shuffle:
            rnd = random.Random(job.seed + job.epoch)
            rnd.shuffle(samples)

        # Rank partitioning: disjoint striding.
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
        """
        Deterministic seed namespace for stochastic transforms.

        This lets workers re-materialize a batch consistently.

        The proto currently uses signed int64, so clamp the generated value into
        the valid protobuf int64 range.
        """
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

    # def _transform_seed(
    #     self,
    #     *,
    #     job: JobState,
    #     batch_index: int,
    #     samples: Iterable[SampleRef],
    # ) -> int:
    #     """
    #     Deterministic seed namespace for stochastic transforms.

    #     This lets workers re-materialize a batch consistently.
    #     """
    #     digest = stable_hash(
    #         [
    #             "transform-seed",
    #             job.job_id,
    #             job.dataset_id,
    #             job.dataset_version,
    #             job.pipeline_id,
    #             job.pipeline_version,
    #             job.epoch,
    #             job.rank,
    #             batch_index,
    #             tuple(sample.sample_id for sample in samples),
    #             job.seed,
    #         ]
    #     )
    #     # Keep it within Python int-friendly size.
    #     return int(digest[:16], 16)

    def _cache_key(
        self,
        *,
        job: JobState,
        batch_index: int,
        samples: Iterable[SampleRef],
        transform_seed: int,
    ) -> str:
        """
        Stable identity for reusable batch cache.

        If two jobs are fully compatible (same dataset version, pipeline version,
        sample ordering, and transform seed), they will generate the same cache key.
        """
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


# -----------------------------------------------------------------------------
# Convenience helpers for local development
# -----------------------------------------------------------------------------


def build_demo_manifest(
    *,
    dataset_id: str = "demo-dataset",
    dataset_version: str = "v1",
    num_shards: int = 8,
    records_per_shard: int = 16,
    source_prefix: str = "memory://demo",
) -> DatasetManifest:
    """
    Helper for local testing.

    Generates a deterministic in-memory manifest with stable sample IDs.
    """
    samples: List[SampleRef] = []
    for shard_idx in range(num_shards):
        shard_id = f"shard-{shard_idx}"
        source_uri = f"{source_prefix}/{shard_id}"
        for offset in range(records_per_shard):
            samples.append(
                SampleRef(
                    sample_id=f"{dataset_id}:{dataset_version}:{shard_id}:{offset}",
                    shard_id=shard_id,
                    offset=offset,
                    source_uri=source_uri,
                    metadata={},
                )
            )

    return DatasetManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        samples=samples,
        metadata={
            "num_shards": num_shards,
            "records_per_shard": records_per_shard,
        },
    )