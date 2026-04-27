"""
benchmark_batch_scoring.py

Purpose
-------
Microbenchmark the *batch scoring* part of the coordinator scheduler.

This script focuses on the earlier coordinator-side scoring logic rather than
worker task assignment. It benchmarks and inspects:

- compute_job_urgency(...)
- score_batch(...)
- choose_next_batch_for_job(...)

Use this to answer questions like:
- Do near batches score higher than far batches?
- Does reuse potential increase score as expected?
- Does urgency dominate when a job is starved?
- Is cache-ready behavior rewarded strongly enough?
- How expensive is batch scoring as the candidate window grows?

This script is intentionally synthetic:
- no gRPC
- no workers
- no trainer loop
- no real manifests

It builds lightweight fake coordinator state and exercises the scheduler methods
directly.

Outputs
-------
1. Scenario-based score breakdowns for small, interpretable cases
2. Timing stats for score_batch(...) and choose_next_batch_for_job(...)
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field
from typing import Any

from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.common.models import CacheStatus, StorageClass, now_ms

# ---------------------------------------------------------------------
# Lightweight fake coordinator state
# ---------------------------------------------------------------------


@dataclass
class FakeCursor:
    next_batch_index: int = 0


@dataclass
class FakeJob:
    job_id: str
    dataset_id: str = "dset"
    dataset_version: str = "v1"
    pipeline_id: str = "pipe"
    pipeline_version: str = "v1"
    batch_size: int = 16
    epoch: int = 0
    cursor: FakeCursor = field(default_factory=FakeCursor)


@dataclass
class FakeJobMetrics:
    pending_batch_requests: int = 0
    last_commit_at_ms: int | None = None
    data_bottleneck_percent: float = 0.0


@dataclass
class FakeBatchSpec:
    job_id: str
    batch_id: str
    cache_key: str
    batch_index: int
    dataset_id: str = "dset"
    dataset_version: str = "v1"
    pipeline_id: str = "pipe"
    pipeline_version: str = "v1"
    batch_size: int = 16
    epoch: int = 0


@dataclass
class FakeCacheEntry:
    cache_key: str
    status: CacheStatus = CacheStatus.READY
    storage_class: StorageClass = StorageClass.REUSABLE
    location: str = ""
    expires_at_ms: int = 0
    worker_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class FakeStore:
    def __init__(
        self,
        *,
        jobs: dict[str, FakeJob],
        metrics: dict[str, FakeJobMetrics],
        planned_windows: dict[str, list[FakeBatchSpec]] | None = None,
        ready_batch_ids: set[str] | None = None,
        in_progress_batch_ids: set[str] | None = None,
        cache_entries: dict[str, FakeCacheEntry] | None = None,
    ) -> None:
        self._jobs = jobs
        self._metrics = metrics
        self._planned_windows = planned_windows or {}
        self._ready_batch_ids = ready_batch_ids or set()
        self._in_progress_batch_ids = in_progress_batch_ids or set()
        self._cache_entries = cache_entries or {}

    def get_job(self, job_id: str) -> FakeJob:
        return self._jobs[job_id]

    def list_active_jobs(self) -> list[FakeJob]:
        return list(self._jobs.values())

    def is_job_active(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_job_metrics(self, job_id: str) -> FakeJobMetrics:
        return self._metrics[job_id]

    def get_planned_window(self, job_id: str) -> list[FakeBatchSpec]:
        return list(self._planned_windows.get(job_id, []))

    def is_batch_ready(self, batch_id: str) -> bool:
        return batch_id in self._ready_batch_ids

    def is_batch_in_progress(self, batch_id: str) -> bool:
        return batch_id in self._in_progress_batch_ids

    def get_cache_entry(self, cache_key: str) -> FakeCacheEntry | None:
        return self._cache_entries.get(cache_key)

    def next_uncommitted_specs(self, job_id: str) -> list[FakeBatchSpec]:
        job = self._jobs[job_id]
        candidates = self._planned_windows.get(job_id, [])
        return [spec for spec in candidates if spec.batch_index >= job.cursor.next_batch_index]


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    idx = max(0, min(len(values) - 1, int(round((len(values) - 1) * p))))
    return values[idx]


def make_job(job_id: str, *, next_batch_index: int = 0, batch_size: int = 16) -> FakeJob:
    return FakeJob(
        job_id=job_id,
        batch_size=batch_size,
        cursor=FakeCursor(next_batch_index=next_batch_index),
    )


def make_spec(
    job_id: str,
    batch_index: int,
    *,
    batch_size: int = 16,
    dataset_id: str = "dset",
    dataset_version: str = "v1",
    pipeline_id: str = "pipe",
    pipeline_version: str = "v1",
    epoch: int = 0,
) -> FakeBatchSpec:
    return FakeBatchSpec(
        job_id=job_id,
        batch_id=f"{job_id}_batch_{batch_index}",
        cache_key=f"{job_id}_cache_{batch_index}",
        batch_index=batch_index,
        batch_size=batch_size,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        pipeline_id=pipeline_id,
        pipeline_version=pipeline_version,
        epoch=epoch,
    )


def print_score_breakdown(
    *,
    scheduler: BatchflowScheduler,
    job: FakeJob,
    spec: FakeBatchSpec,
    store: FakeStore,
) -> None:
    urgency = scheduler.compute_job_urgency(job, store)
    distance = max(0, spec.batch_index - job.cursor.next_batch_index)
    proximity = 1.0 / (1.0 + distance)
    reuse_bonus = scheduler.estimate_reuse_potential(spec, store)
    materialization_cost = scheduler.estimate_materialization_cost(spec, store)
    size_penalty = scheduler.estimate_size_penalty(spec)

    entry = store.get_cache_entry(spec.cache_key)
    exact_ready = entry is not None and entry.status == CacheStatus.READY
    ready_bonus = scheduler.config.ready_bonus if exact_ready else 0.0

    score = scheduler.score_batch(spec, job, store)

    print(
        f"  job={job.job_id} batch_index={spec.batch_index} batch_size={spec.batch_size} "
        f"urgency={urgency:.3f} proximity={proximity:.3f} reuse={reuse_bonus:.3f} "
        f"cost={materialization_cost:.3f} size_penalty={size_penalty:.3f} "
        f"ready_bonus={ready_bonus:.3f} final_score={score:.3f}"
    )


# ---------------------------------------------------------------------
# Scenario-based sanity checks
# ---------------------------------------------------------------------


def scenario_near_vs_far() -> None:
    print("\n=== scenario: near vs far batch ===")

    scheduler = BatchflowScheduler(SchedulerConfig())

    job = make_job("job0", next_batch_index=10)
    near_spec = make_spec("job0", batch_index=10)
    far_spec = make_spec("job0", batch_index=20)

    store = FakeStore(
        jobs={"job0": job},
        metrics={"job0": FakeJobMetrics()},
        planned_windows={"job0": [near_spec, far_spec]},
    )

    print_score_breakdown(scheduler=scheduler, job=job, spec=near_spec, store=store)
    print_score_breakdown(scheduler=scheduler, job=job, spec=far_spec, store=store)

    chosen = scheduler.choose_next_batch_for_job("job0", store)
    assert chosen is not None
    print(f"  chosen_batch_index={chosen.batch_index}")


def scenario_reuse_bonus() -> None:
    print("\n=== scenario: reuse bonus ===")

    scheduler = BatchflowScheduler(SchedulerConfig())

    job_a = make_job("jobA", next_batch_index=0)
    job_b = make_job("jobB", next_batch_index=0)

    shared_spec = make_spec(
        "jobA",
        batch_index=0,
        dataset_id="shared",
        dataset_version="v1",
        pipeline_id="pipe",
        pipeline_version="v1",
        epoch=0,
        batch_size=16,
    )
    nonshared_spec = make_spec(
        "jobA",
        batch_index=1,
        dataset_id="unique",
        dataset_version="v1",
        pipeline_id="pipe",
        pipeline_version="v1",
        epoch=0,
        batch_size=16,
    )

    # jobB is compatible with the shared spec only
    job_b.dataset_id = "shared"
    job_b.dataset_version = "v1"
    job_b.pipeline_id = "pipe"
    job_b.pipeline_version = "v1"
    job_b.batch_size = 16
    job_b.epoch = 0

    store = FakeStore(
        jobs={"jobA": job_a, "jobB": job_b},
        metrics={"jobA": FakeJobMetrics(), "jobB": FakeJobMetrics()},
        planned_windows={"jobA": [shared_spec, nonshared_spec]},
    )

    print_score_breakdown(scheduler=scheduler, job=job_a, spec=shared_spec, store=store)
    print_score_breakdown(scheduler=scheduler, job=job_a, spec=nonshared_spec, store=store)


def scenario_ready_bonus() -> None:
    print("\n=== scenario: ready bonus ===")

    scheduler = BatchflowScheduler(SchedulerConfig())

    job = make_job("job0", next_batch_index=0)
    ready_spec = make_spec("job0", batch_index=0)
    cold_spec = make_spec("job0", batch_index=1)

    cache_entries = {
        ready_spec.cache_key: FakeCacheEntry(
            cache_key=ready_spec.cache_key,
            status=CacheStatus.READY,
            storage_class=StorageClass.REUSABLE,
        )
    }

    store = FakeStore(
        jobs={"job0": job},
        metrics={"job0": FakeJobMetrics()},
        planned_windows={"job0": [ready_spec, cold_spec]},
        cache_entries=cache_entries,
    )

    print_score_breakdown(scheduler=scheduler, job=job, spec=ready_spec, store=store)
    print_score_breakdown(scheduler=scheduler, job=job, spec=cold_spec, store=store)

    chosen = scheduler.choose_next_batch_for_job("job0", store)
    assert chosen is not None
    print(f"  chosen_batch_index={chosen.batch_index}")


def scenario_urgency() -> None:
    print("\n=== scenario: urgency / starvation ===")

    scheduler = BatchflowScheduler(SchedulerConfig(ready_ahead_target=4))

    starved_job = make_job("starved", next_batch_index=100)
    healthy_job = make_job("healthy", next_batch_index=100)

    specs_starved = [make_spec("starved", batch_index=i) for i in range(100, 104)]
    specs_healthy = [make_spec("healthy", batch_index=i) for i in range(100, 104)]

    metrics = {
        "starved": FakeJobMetrics(
            pending_batch_requests=3,
            last_commit_at_ms=now_ms() - 5000,
        ),
        "healthy": FakeJobMetrics(
            pending_batch_requests=0,
            last_commit_at_ms=now_ms(),
        ),
    }

    ready_batches = {specs_healthy[0].batch_id, specs_healthy[1].batch_id, specs_healthy[2].batch_id}
    in_progress_batches = {specs_healthy[3].batch_id}

    store = FakeStore(
        jobs={"starved": starved_job, "healthy": healthy_job},
        metrics=metrics,
        planned_windows={"starved": specs_starved, "healthy": specs_healthy},
        ready_batch_ids=ready_batches,
        in_progress_batch_ids=in_progress_batches,
    )

    print("  starved urgency:", f"{scheduler.compute_job_urgency(starved_job, store):.3f}")
    print("  healthy urgency:", f"{scheduler.compute_job_urgency(healthy_job, store):.3f}")

    print_score_breakdown(
        scheduler=scheduler,
        job=starved_job,
        spec=specs_starved[0],
        store=store,
    )
    print_score_breakdown(
        scheduler=scheduler,
        job=healthy_job,
        spec=specs_healthy[0],
        store=store,
    )


# ---------------------------------------------------------------------
# Timing microbenchmarks
# ---------------------------------------------------------------------


def benchmark_score_batch(
    *,
    num_jobs: int,
    repeats: int,
) -> dict[str, float]:
    scheduler = BatchflowScheduler(SchedulerConfig())

    jobs = {
        f"job{i}": make_job(f"job{i}", next_batch_index=i % 10)
        for i in range(num_jobs)
    }
    metrics = {
        job_id: FakeJobMetrics(
            pending_batch_requests=(i % 4),
            last_commit_at_ms=now_ms() - (i % 7) * 1000,
        )
        for i, job_id in enumerate(jobs.keys())
    }

    store = FakeStore(
        jobs=jobs,
        metrics=metrics,
    )

    specs = [
        make_spec(
            f"job{i % num_jobs}",
            batch_index=(i % 64),
            batch_size=16 + (i % 4) * 16,
        )
        for i in range(repeats)
    ]

    times_ms: list[float] = []
    for spec in specs:
        job = jobs[spec.job_id]
        t0 = time.perf_counter()
        _ = scheduler.score_batch(spec, job, store)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

    return {
        "mean_ms": statistics.mean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": percentile(times_ms, 0.95),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def benchmark_choose_next_batch_for_job(
    *,
    candidate_window_size: int,
    repeats: int,
) -> dict[str, float]:
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=candidate_window_size,
        )
    )

    job = make_job("job0", next_batch_index=0)
    specs = [
        make_spec(
            "job0",
            batch_index=i,
            batch_size=16 + (i % 4) * 16,
        )
        for i in range(candidate_window_size * 2)
    ]
    metrics = {"job0": FakeJobMetrics(pending_batch_requests=1)}
    store = FakeStore(
        jobs={"job0": job},
        metrics=metrics,
        planned_windows={"job0": specs},
    )

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        chosen = scheduler.choose_next_batch_for_job("job0", store)
        _ = chosen
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

    return {
        "mean_ms": statistics.mean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": percentile(times_ms, 0.95),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def run_timing_benchmarks() -> None:
    print("\n=== timing benchmark: score_batch(...) ===")
    for num_jobs in (1, 8, 32, 128):
        stats = benchmark_score_batch(num_jobs=num_jobs, repeats=2000)
        print(
            f"  num_jobs={num_jobs:3d} "
            f"mean={stats['mean_ms']:.5f}ms "
            f"median={stats['median_ms']:.5f}ms "
            f"p95={stats['p95_ms']:.5f}ms "
            f"min={stats['min_ms']:.5f}ms "
            f"max={stats['max_ms']:.5f}ms"
        )

    print("\n=== timing benchmark: choose_next_batch_for_job(...) ===")
    for candidate_window_size in (4, 8, 16, 32, 64, 128):
        stats = benchmark_choose_next_batch_for_job(
            candidate_window_size=candidate_window_size,
            repeats=1000,
        )
        print(
            f"  window={candidate_window_size:3d} "
            f"mean={stats['mean_ms']:.5f}ms "
            f"median={stats['median_ms']:.5f}ms "
            f"p95={stats['p95_ms']:.5f}ms "
            f"min={stats['min_ms']:.5f}ms "
            f"max={stats['max_ms']:.5f}ms"
        )


def main() -> None:
    print("=== batch scoring benchmark ===")

    scenario_near_vs_far()
    scenario_reuse_bonus()
    scenario_ready_bonus()
    scenario_urgency()

    run_timing_benchmarks()


if __name__ == "__main__":
    main()