"""
benchmark_scheduler_decisions.py

Purpose
-------
Microbenchmark scheduler *decision quality* on small synthetic states.

This script does not run workers, RPCs, or training loops. Instead, it creates
synthetic pending tasks and job metrics, then asks the scheduler which task it
would choose next.

Use this to answer questions like:
- Does trainer_feedback prefer the most data-bottlenecked job?
- How strong is the effect of trainer_feedback_weight?
- When does base task priority still dominate?
- priority is here the score the scheduler computed earlier using score_batch(...)
- What does each policy choose in easy-to-understand scenarios?

Outputs
-------
Prints per-scenario rankings and selected jobs/tasks for:
- fifo_static
- coordinator_adaptive
- trainer_feedback
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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
    def __init__(
        self,
        *,
        jobs: dict[str, FakeJob],
        metrics: dict[str, FakeJobMetrics],
        pending_tasks: list[FakeTaskState],
    ) -> None:
        self._jobs = jobs
        self._metrics = metrics
        self._pending_tasks = pending_tasks

    def list_pending_tasks(self) -> list[FakeTaskState]:
        return list(self._pending_tasks)

    def is_job_active(self, job_id: str) -> bool:
        return job_id in self._jobs

    def get_job_metrics(self, job_id: str) -> FakeJobMetrics:
        return self._metrics[job_id]

    # Methods below are only needed if you use coordinator_adaptive task creation paths.
    def list_active_jobs(self) -> list[FakeJob]:
        return list(self._jobs.values())

    def get_job(self, job_id: str) -> FakeJob:
        return self._jobs[job_id]

    def get_planned_window(self, job_id: str) -> list[FakeBatchSpec]:
        return []

    def is_batch_ready(self, batch_id: str) -> bool:
        return False

    def is_batch_in_progress(self, batch_id: str) -> bool:
        return False

    def get_cache_entry(self, cache_key: str) -> None:
        return None


# ---------------------------------------------------------------------
# Scenario helpers
# ---------------------------------------------------------------------


def make_task(job_id: str, batch_index: int, priority: float, created_at_ms: int) -> FakeTaskState:
    spec = FakeBatchSpec(
        job_id=job_id,
        batch_id=f"{job_id}_batch_{batch_index}",
        cache_key=f"{job_id}_cache_{batch_index}",
        batch_index=batch_index,
    )
    task = FakeTask(
        task_id=f"task_{job_id}_{batch_index}",
        batch_spec=spec,
        priority=priority,
        created_at_ms=created_at_ms,
    )
    return FakeTaskState(task=task)


def run_scenario(
    *,
    scenario_name: str,
    jobs: dict[str, FakeJob],
    metrics: dict[str, FakeJobMetrics],
    pending_tasks: list[FakeTaskState],
    trainer_feedback_weight: float = 100.0,
) -> None:
    print(f"\n=== {scenario_name} ===")

    for mode in ("fifo_static", "coordinator_adaptive", "trainer_feedback"):
        scheduler = BatchflowScheduler(
            SchedulerConfig(
                scheduling_mode=mode,
                trainer_feedback_weight=trainer_feedback_weight,
            )
        )
        store = FakeStore(jobs=jobs, metrics=metrics, pending_tasks=pending_tasks)

        ranked = sorted(
            pending_tasks,
            key=lambda ts: scheduler.score_pending_task(ts, store),
            reverse=True,
        )
        chosen = scheduler.choose_next_task_for_worker(worker_id="w0", store=store)

        print(f"\nmode={mode}")
        for i, ts in enumerate(ranked[:5], start=1):
            task = ts.task
            job_id = task.batch_spec.job_id
            bottleneck = metrics[job_id].data_bottleneck_percent
            score = scheduler.score_pending_task(ts, store)
            print(
                f"  rank={i} "
                f"job={job_id} "
                f"batch_index={task.batch_spec.batch_index} "
                f"base_priority={task.priority:.3f} "
                f"bottleneck={bottleneck:.3f} "
                f"final_score={score:.3f}"
            )

        assert chosen is not None
        print(
            f"chosen: job={chosen.task.batch_spec.job_id} "
            f"batch_index={chosen.task.batch_spec.batch_index}"
        )


def main() -> None:
    jobs = {
        "fast": FakeJob(job_id="fast"),
        "slow": FakeJob(job_id="slow"),
    }

    # Scenario 1: equal base priority, one job much more data-bottlenecked.
    metrics_1 = {
        "fast": FakeJobMetrics(data_bottleneck_percent=0.95),
        "slow": FakeJobMetrics(data_bottleneck_percent=0.10),
    }
    tasks_1 = [
        make_task("fast", batch_index=0, priority=10.0, created_at_ms=100),
        make_task("slow", batch_index=0, priority=10.0, created_at_ms=101),
    ]
    run_scenario(
        scenario_name="equal_base_priority_different_bottleneck",
        jobs=jobs,
        metrics=metrics_1,
        pending_tasks=tasks_1,
    )

    # Scenario 2: slow job has higher base priority, fast job has much higher trainer feedback.
    metrics_2 = {
        "fast": FakeJobMetrics(data_bottleneck_percent=0.90),
        "slow": FakeJobMetrics(data_bottleneck_percent=0.15),
    }
    tasks_2 = [
        make_task("fast", batch_index=2, priority=30.0, created_at_ms=100),
        make_task("slow", batch_index=1, priority=70.0, created_at_ms=101),
    ]
    run_scenario(
        scenario_name="high_base_priority_vs_high_feedback",
        jobs=jobs,
        metrics=metrics_2,
        pending_tasks=tasks_2,
        trainer_feedback_weight=100.0,
    )

    # Scenario 3: three jobs, mixed priorities and bottlenecks.
    jobs_3 = {
        "a": FakeJob(job_id="a"),
        "b": FakeJob(job_id="b"),
        "c": FakeJob(job_id="c"),
    }
    metrics_3 = {
        "a": FakeJobMetrics(data_bottleneck_percent=0.85),
        "b": FakeJobMetrics(data_bottleneck_percent=0.45),
        "c": FakeJobMetrics(data_bottleneck_percent=0.05),
    }
    tasks_3 = [
        make_task("a", batch_index=5, priority=40.0, created_at_ms=100),
        make_task("b", batch_index=4, priority=50.0, created_at_ms=101),
        make_task("c", batch_index=3, priority=60.0, created_at_ms=102),
    ]
    run_scenario(
        scenario_name="three_job_mixed",
        jobs=jobs_3,
        metrics=metrics_3,
        pending_tasks=tasks_3,
    )


if __name__ == "__main__":
    main()