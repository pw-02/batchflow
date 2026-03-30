from __future__ import annotations

import heapq
from collections import defaultdict
from copy import deepcopy

from batchflow.simulation.sim_cache.sim_types import (
    CacheEntry,
    JobRequestEvent,
    JobRuntimeStats,
    SimulationResult,
    SimulationStats,
)
from batchflow.simulation.sim_cache.workloads import build_oracle_request_index


class ThroughputCacheSimulator:
    def __init__(
        self,
        *,
        workload,
        policy,
        capacity_bytes: int,
    ) -> None:
        self.workload = workload
        self.policy = policy
        self.capacity_bytes = capacity_bytes

        self.jobs = workload.jobs
        self.job_requests = workload.job_requests

        self.oracle_index = build_oracle_request_index(self.job_requests)
        self.job_positions = {job_id: 0 for job_id in self.job_requests.keys()}

        self.cache: dict[str, CacheEntry] = {}
        self.current_bytes = 0

        self.stats = SimulationStats()
        self.per_job_stats: dict[str, JobRuntimeStats] = defaultdict(JobRuntimeStats)

        self.event_heap: list[JobRequestEvent] = []
        self._seq = 0

        for job_id, reqs in self.job_requests.items():
            if reqs:
                self._push_event(time=0.0, job_id=job_id)

        self.now = 0.0

    def _push_event(self, *, time: float, job_id: str) -> None:
        idx = self.job_positions[job_id]
        if idx >= len(self.job_requests[job_id]):
            return
        req = self.job_requests[job_id][idx]
        self._seq += 1
        heapq.heappush(self.event_heap, JobRequestEvent(time=time, seq=self._seq, request=req))

    def _future_consumers_for_key(self, batch_key: str) -> tuple[set[str], int, float | None]:
        entries = self.oracle_index.get(batch_key, [])
        remaining_jobs: set[str] = set()
        remaining_count = 0
        next_use_time = None

        best_dt = None

        for job_id, req_idx in entries:
            current_pos = self.job_positions[job_id]
            if req_idx > current_pos:
                remaining_jobs.add(job_id)
                remaining_count += 1

                approx_dt = req_idx - current_pos
                if best_dt is None or approx_dt < best_dt:
                    best_dt = approx_dt

        if best_dt is not None:
            next_use_time = self.now + float(best_dt)

        return remaining_jobs, remaining_count, next_use_time

    def _build_entry(self, req) -> CacheEntry:
        remaining_jobs, remaining_count, next_use_time = self._future_consumers_for_key(req.batch_key)
        return CacheEntry(
            batch_key=req.batch_key,
            size_bytes=req.size_bytes,
            inserted_at=self.now,
            last_access_at=self.now,
            access_count=1,
            remaining_jobs=remaining_jobs,
            remaining_request_count=remaining_count,
            next_use_time=next_use_time,
        )

    def _refresh_entry_future_metadata(self, entry: CacheEntry) -> None:
        remaining_jobs, remaining_count, next_use_time = self._future_consumers_for_key(entry.batch_key)
        entry.remaining_jobs = remaining_jobs
        entry.remaining_request_count = remaining_count
        entry.next_use_time = next_use_time

    def _evict_until_fits(self, size_needed: int) -> None:
        while self.current_bytes + size_needed > self.capacity_bytes and self.cache:
            victim_key = self.policy.choose_victim(
                cache=self.cache,
                now=self.now,
                jobs=self.jobs,
            )
            victim = self.cache.pop(victim_key)
            self.current_bytes -= victim.size_bytes
            self.stats.total_evictions += 1
            self.stats.total_bytes_evicted += victim.size_bytes

    def run(self) -> SimulationResult:
        while self.event_heap:
            ev = heapq.heappop(self.event_heap)
            self.now = ev.time

            req = ev.request
            job = self.jobs[req.job_id]
            job_stats = self.per_job_stats[req.job_id]

            self.stats.total_requests += 1
            job_stats.requests += 1

            if req.batch_key in self.cache:
                entry = self.cache[req.batch_key]
                self.stats.total_hits += 1
                job_stats.hits += 1

                saved_data_time = max(job.miss_data_time_sec - job.hit_data_time_sec, 0.0)
                data_time = job.hit_data_time_sec

                entry.last_access_at = self.now
                entry.access_count += 1
                self.policy.on_hit(entry=entry, now=self.now, job=job)

            else:
                self.stats.total_misses += 1
                job_stats.misses += 1

                saved_data_time = 0.0
                data_time = job.miss_data_time_sec

                if req.size_bytes <= self.capacity_bytes:
                    self._evict_until_fits(req.size_bytes)

                    entry = self._build_entry(req)
                    self.cache[req.batch_key] = entry
                    self.current_bytes += entry.size_bytes
                    self.stats.total_insertions += 1
                    self.stats.total_bytes_inserted += entry.size_bytes
                    self.policy.on_insert(entry=entry, now=self.now, job=job)

            step_time = data_time + job.compute_time_sec

            job_stats.steps_completed += 1
            job_stats.total_data_time_sec += data_time
            job_stats.total_compute_time_sec += job.compute_time_sec
            job_stats.total_step_time_sec += step_time
            job_stats.total_saved_data_time_sec += saved_data_time

            self.stats.total_saved_data_time_sec += saved_data_time

            self.job_positions[req.job_id] += 1

            if req.batch_key in self.cache:
                self._refresh_entry_future_metadata(self.cache[req.batch_key])

            next_time = self.now + step_time
            self._push_event(time=next_time, job_id=req.job_id)

        return SimulationResult(
            policy_name=self.policy.name,
            capacity_bytes=self.capacity_bytes,
            total_time_sec=self.now,
            stats=deepcopy(self.stats),
            per_job_stats=deepcopy(dict(self.per_job_stats)),
            final_cache_entries=len(self.cache),
            final_cache_bytes=self.current_bytes,
        )