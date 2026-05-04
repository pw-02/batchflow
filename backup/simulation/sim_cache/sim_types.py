from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    batch_size: int
    compute_time_sec: float
    miss_data_time_sec: float
    hit_data_time_sec: float


@dataclass(frozen=True)
class BatchRequest:
    job_id: str
    batch_key: str
    size_bytes: int


@dataclass(order=True, frozen=True)
class JobRequestEvent:
    time: float
    seq: int
    request: BatchRequest


@dataclass
class CacheEntry:
    batch_key: str
    size_bytes: int
    inserted_at: float
    last_access_at: float
    access_count: int = 0

    # Future usefulness metadata
    remaining_jobs: set[str] = field(default_factory=set)
    remaining_request_count: int = 0
    next_use_time: float | None = None


@dataclass
class JobRuntimeStats:
    requests: int = 0
    hits: int = 0
    misses: int = 0
    steps_completed: int = 0

    total_compute_time_sec: float = 0.0
    total_data_time_sec: float = 0.0
    total_step_time_sec: float = 0.0
    total_saved_data_time_sec: float = 0.0

    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests > 0 else 0.0

    def samples_per_sec(self, batch_size: int) -> float:
        return (
            self.steps_completed * batch_size / self.total_step_time_sec
            if self.total_step_time_sec > 0
            else 0.0
        )

    def avg_data_time_sec(self) -> float:
        return self.total_data_time_sec / self.steps_completed if self.steps_completed > 0 else 0.0

    def avg_compute_time_sec(self) -> float:
        return self.total_compute_time_sec / self.steps_completed if self.steps_completed > 0 else 0.0

    def data_bottleneck_percent(self) -> float:
        denom = self.total_data_time_sec + self.total_compute_time_sec
        return self.total_data_time_sec / denom if denom > 0 else 0.0


@dataclass
class SimulationStats:
    total_requests: int = 0
    total_hits: int = 0
    total_misses: int = 0
    total_insertions: int = 0
    total_evictions: int = 0
    total_bytes_inserted: int = 0
    total_bytes_evicted: int = 0
    total_saved_data_time_sec: float = 0.0

    def hit_rate(self) -> float:
        return self.total_hits / self.total_requests if self.total_requests > 0 else 0.0


@dataclass
class SimulationResult:
    policy_name: str
    capacity_bytes: int
    total_time_sec: float
    stats: SimulationStats
    per_job_stats: dict[str, JobRuntimeStats]
    final_cache_entries: int
    final_cache_bytes: int

    def total_samples_per_sec(self, jobs: dict[str, JobSpec]) -> float:
        total_samples = 0
        for job_id, js in self.per_job_stats.items():
            total_samples += js.steps_completed * jobs[job_id].batch_size
        return total_samples / self.total_time_sec if self.total_time_sec > 0 else 0.0


class CachePolicy(Protocol):
    name: str

    def on_hit(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        ...

    def on_insert(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        ...

    def choose_victim(
        self,
        *,
        cache: dict[str, CacheEntry],
        now: float,
        jobs: dict[str, JobSpec],
    ) -> str:
        ...