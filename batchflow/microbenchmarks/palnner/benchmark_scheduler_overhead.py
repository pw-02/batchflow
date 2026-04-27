"""
benchmark_scheduler_overhead.py

Purpose
-------
Microbenchmark scheduler *decision overhead* as the number of pending tasks grows.

This isolates the cost of choose_next_task_for_worker() and score_pending_task()
without running workers or training.

Use this to answer questions like:
- Is trainer_feedback materially slower than coordinator_adaptive?
- How does decision latency scale with pending task count?
- Do we need a more efficient data structure later?

Outputs
-------
Prints mean / p50 / p95 scheduler decision time for each mode and task count.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig


# ---------------------------------------------------------------------
# Lightweight fake coordinator state
# ---------------------------------------------------------------------


@dataclass
class FakeJobMetrics:
    pending_batch_requests: int = 0
    last_commit_at_ms: int | None = None
    data_bottleneck_percent: float = 0.0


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
class FakeTask:
    task_id: str
    batch_spec: FakeBatchSpec
    priority: float
    created_at_ms: int = 0


@dataclass
class FakeTaskState:
    task: FakeTask


class FakeStore:
    def __init__(self, jobs, metrics, pending_tasks) -> None:
        self._jobs = jobs
        self._metrics = metrics
        self._pending_tasks = pending_tasks

    def list_pending_tasks(self):
        return self._pending_tasks

    def is_job_active(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_job_metrics(self, job_id: str):
        return self._metrics[job_id]


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    k = max(0, min(len(values) - 1, int(round((len(values) - 1) * p))))
    s = sorted(values)
    return s[k]


def build_state(num_jobs: int, num_tasks: int):
    jobs = {f"job{i}": FakeJob(job_id=f"job{i}") for i in range(num_jobs)}
    metrics = {
        job_id: FakeJobMetrics(data_bottleneck_percent=((i % 10) / 10.0))
        for i, job_id in enumerate(jobs.keys())
    }

    tasks: list[FakeTaskState] = []
    for i in range(num_tasks):
        job_id = f"job{i % num_jobs}"
        spec = FakeBatchSpec(
            job_id=job_id,
            batch_id=f"{job_id}_batch_{i}",
            cache_key=f"{job_id}_cache_{i}",
            batch_index=i,
        )
        task = FakeTask(
            task_id=f"task_{i}",
            batch_spec=spec,
            priority=float((i * 7) % 100),
            created_at_ms=i,
        )
        tasks.append(FakeTaskState(task=task))

    return FakeStore(jobs, metrics, tasks)


def benchmark_mode(
    *,
    mode: str,
    num_jobs: int,
    num_tasks: int,
    repeats: int,
) -> dict[str, float]:
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            scheduling_mode=mode,
            trainer_feedback_weight=100.0,
        )
    )
    store = build_state(num_jobs=num_jobs, num_tasks=num_tasks)

    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        choice = scheduler.choose_next_task_for_worker(worker_id="w0", store=store)
        _ = choice
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

    return {
        "mean_ms": statistics.mean(times_ms),
        "median_ms": statistics.median(times_ms),
        "p95_ms": percentile(times_ms, 0.95),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
    }


def main() -> None:
    num_jobs_options = [2, 8, 32]
    num_tasks_options = [10, 100, 1000, 5000]
    modes = ["fifo_static", "coordinator_adaptive", "trainer_feedback"]
    repeats = 200

    print("=== scheduler overhead benchmark ===")
    print(f"repeats={repeats}")

    for num_jobs in num_jobs_options:
        for num_tasks in num_tasks_options:
            print(f"\nnum_jobs={num_jobs} num_tasks={num_tasks}")
            for mode in modes:
                stats = benchmark_mode(
                    mode=mode,
                    num_jobs=num_jobs,
                    num_tasks=num_tasks,
                    repeats=repeats,
                )
                print(
                    f"  mode={mode:17s} "
                    f"mean={stats['mean_ms']:.4f}ms "
                    f"median={stats['median_ms']:.4f}ms "
                    f"p95={stats['p95_ms']:.4f}ms "
                    f"min={stats['min_ms']:.4f}ms "
                    f"max={stats['max_ms']:.4f}ms"
                )


if __name__ == "__main__":
    main()