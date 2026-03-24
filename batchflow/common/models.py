from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional


# -----------------------------------------------------------------------------
# Enums
# -----------------------------------------------------------------------------


class StorageClass(str, Enum):
    REUSABLE = "reusable"
    TRANSIENT = "transient"


class CacheStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"
    EVICTED = "evicted"


class DeliveryMode(str, Enum):
    CACHE = "cache"
    TRANSIENT = "transient"
    PENDING = "pending"
    FAILED = "failed"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def now_ms() -> int:
    return int(time.time() * 1000)


def make_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def stable_hash(parts: Iterable[Any]) -> str:
    normalized = json.dumps(list(parts), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# -----------------------------------------------------------------------------
# Manifest / sample-level objects
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SampleRef:
    """
    Logical reference to a training sample.

    `sample_id` should be stable across runs for the same dataset version.
    `source_uri`, `shard_id`, and `offset` allow workers to retrieve the sample.
    """

    sample_id: str
    shard_id: str
    offset: int
    source_uri: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetManifest:
    """
    Immutable description of the dataset view used by planning.

    For a first implementation we keep the manifest flat as a list of samples.
    A later version can replace this with shard/range-based manifests.
    """

    dataset_id: str
    dataset_version: str
    samples: List[SampleRef]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def sample_count(self) -> int:
        return len(self.samples)


# -----------------------------------------------------------------------------
# Planning / execution objects
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class BatchSpec:
    """
    Deterministic description of a batch.

    This is the key abstraction in the planner-centric design:
    it defines *what* batch should exist without requiring it to be materialized
    yet. Workers turn BatchSpec -> payload.
    """

    batch_id: str
    cache_key: str
    job_id: str
    dataset_id: str
    dataset_version: str
    pipeline_id: str
    pipeline_version: str
    epoch: int
    batch_index: int
    rank: int
    world_size: int
    batch_size: int
    ordered_samples: List[SampleRef]
    transform_seed: int
    planned_at_ms: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def sample_ids(self) -> List[str]:
        return [s.sample_id for s in self.ordered_samples]

    def storage_identity(self) -> tuple[Any, ...]:
        return (
            self.dataset_id,
            self.dataset_version,
            self.pipeline_id,
            self.pipeline_version,
            self.epoch,
            self.rank,
            self.batch_index,
            self.transform_seed,
            tuple(self.sample_ids()),
        )


@dataclass(frozen=True)
class MaterializationTask:
    """
    Work unit handed to a worker.

    Workers pull these tasks from the dispatcher/planner and materialize the
    corresponding BatchSpec into reusable cache or transient staging.
    """

    task_id: str
    batch_spec: BatchSpec
    priority: float
    storage_class: StorageClass
    created_at_ms: int
    not_before_ms: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CacheEntry:
    """
    Global metadata for a materialized object.

    The dispatcher tracks CacheEntry metadata, while the actual bytes live in
    worker-local storage, shared storage, or transient staging.
    """

    cache_key: str
    status: CacheStatus
    storage_class: StorageClass
    location: Optional[str] = None
    size_bytes: int = 0
    worker_id: Optional[str] = None
    created_at_ms: int = field(default_factory=now_ms)
    last_accessed_at_ms: int = field(default_factory=now_ms)
    expires_at_ms: Optional[int] = None
    access_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def touch(self) -> None:
        self.last_accessed_at_ms = now_ms()
        self.access_count += 1

    def is_expired(self, ts_ms: Optional[int] = None) -> bool:
        if self.expires_at_ms is None:
            return False
        ts_ms = now_ms() if ts_ms is None else ts_ms
        return ts_ms >= self.expires_at_ms


# -----------------------------------------------------------------------------
# Job state / progress objects
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class JobCursor:
    """
    Tracks a trainer's committed progress through planned batches.
    """

    job_id: str
    epoch: int
    rank: int
    next_batch_index: int = 0
    last_committed_batch_id: str = ""
    last_committed_batch_index: int = -1
    updated_at_ms: int = field(default_factory=now_ms)

    def advance(self, batch_id: str, batch_index: int) -> "JobCursor":
        return replace(
            self,
            next_batch_index=batch_index + 1,
            last_committed_batch_id=batch_id,
            last_committed_batch_index=batch_index,
            updated_at_ms=now_ms(),
        )


@dataclass
class JobState:
    """
    Planner-side view of an active training job.
    """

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
    cursor: JobCursor = field(default_factory=lambda: JobCursor(job_id="", epoch=0, rank=0))
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        *,
        job_id: str,
        dataset_id: str,
        dataset_version: str,
        pipeline_id: str,
        pipeline_version: str,
        epoch: int,
        rank: int,
        world_size: int,
        batch_size: int,
        drop_last: bool = False,
        shuffle: bool = True,
        seed: int = 0,
        lookahead_batches: int = 32,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "JobState":
        return cls(
            job_id=job_id,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            pipeline_id=pipeline_id,
            pipeline_version=pipeline_version,
            epoch=epoch,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            drop_last=drop_last,
            shuffle=shuffle,
            seed=seed,
            lookahead_batches=lookahead_batches,
            cursor=JobCursor(job_id=job_id, epoch=epoch, rank=rank),
            metadata=metadata or {},
        )


@dataclass(frozen=True)
class BatchHandle:
    """
    Dispatcher response metadata for the next batch.

    `location` points at the payload. For pending batches, it may be empty.
    """

    batch_id: str
    cache_key: str
    delivery_mode: DeliveryMode
    location: str
    expires_at_ms: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)