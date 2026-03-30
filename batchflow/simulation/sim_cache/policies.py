from __future__ import annotations

from dataclasses import dataclass

from  batchflow.simulation.sim_cache.sim_types import CacheEntry, JobSpec

@dataclass
class FIFOPolicy:
    name: str = "fifo"

    def on_hit(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        pass

    def on_insert(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        pass

    def choose_victim(self, *, cache: dict[str, CacheEntry], now: float, jobs: dict[str, JobSpec]) -> str:
        return min(cache.items(), key=lambda kv: kv[1].inserted_at)[0]


@dataclass
class LRUPolicy:
    name: str = "lru"

    def on_hit(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        entry.last_access_at = now

    def on_insert(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        pass

    def choose_victim(self, *, cache: dict[str, CacheEntry], now: float, jobs: dict[str, JobSpec]) -> str:
        return min(cache.items(), key=lambda kv: kv[1].last_access_at)[0]


@dataclass
class LFUPolicy:
    name: str = "lfu"

    def on_hit(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        entry.last_access_at = now
        entry.access_count += 1

    def on_insert(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        pass

    def choose_victim(self, *, cache: dict[str, CacheEntry], now: float, jobs: dict[str, JobSpec]) -> str:
        return min(
            cache.items(),
            key=lambda kv: (kv[1].access_count, kv[1].last_access_at),
        )[0]


@dataclass
class RemainingConsumersPolicy:
    name: str = "remaining_consumers"

    def on_hit(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        entry.last_access_at = now

    def on_insert(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        pass

    def choose_victim(self, *, cache: dict[str, CacheEntry], now: float, jobs: dict[str, JobSpec]) -> str:
        return min(
            cache.items(),
            key=lambda kv: (len(kv[1].remaining_jobs), kv[1].last_access_at),
        )[0]


@dataclass
class ThroughputWeightedScorePolicy:
    """
    Score based on expected throughput/value benefit of future reuse.

    Higher score = more valuable to keep.
    Lower score = evict first.
    """
    name: str = "throughput_weighted_score"

    remaining_jobs_weight: float = 5.0
    access_count_weight: float = 0.5
    next_use_weight: float = 3.0
    recency_weight: float = 0.01
    size_weight: float = 0.000001
    future_value_weight: float = 20.0

    def on_hit(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        entry.last_access_at = now
        entry.access_count += 1

    def on_insert(self, *, entry: CacheEntry, now: float, job: JobSpec) -> None:
        pass

    def _job_hit_value(self, job: JobSpec) -> float:
        # Saved data time is the first-order value.
        return max(job.miss_data_time_sec - job.hit_data_time_sec, 0.0)

    def _future_value(self, entry: CacheEntry, jobs: dict[str, JobSpec]) -> float:
        total = 0.0
        for job_id in entry.remaining_jobs:
            total += self._job_hit_value(jobs[job_id])
        return total

    def _score(self, entry: CacheEntry, now: float, jobs: dict[str, JobSpec]) -> float:
        future_value = self._future_value(entry, jobs)
        age = max(now - entry.last_access_at, 0.0)

        if entry.next_use_time is None:
            next_use_bonus = -1.0
        else:
            distance = max(entry.next_use_time - now, 0.0)
            next_use_bonus = 1.0 / (1.0 + distance)

        return (
            self.future_value_weight * future_value
            + self.remaining_jobs_weight * len(entry.remaining_jobs)
            + self.access_count_weight * entry.access_count
            + self.next_use_weight * next_use_bonus
            - self.recency_weight * age
            - self.size_weight * entry.size_bytes
        )

    def choose_victim(self, *, cache: dict[str, CacheEntry], now: float, jobs: dict[str, JobSpec]) -> str:
        return min(cache.items(), key=lambda kv: self._score(kv[1], now, jobs))[0]


def default_policies():
    return [
        FIFOPolicy(),
        LRUPolicy(),
        LFUPolicy(),
        RemainingConsumersPolicy(),
        ThroughputWeightedScorePolicy(),
    ]