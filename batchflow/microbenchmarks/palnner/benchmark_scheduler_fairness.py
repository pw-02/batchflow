"""
benchmark_scheduler_fairness.py

Purpose
-------
Microbenchmark scheduler *allocation fairness / starvation* under repeated task selection.

This simulates a worker repeatedly asking the scheduler for the next task. After a task
is selected, it is removed and a new task for that same job is appended, so the system
stays under steady pressure.

Use this to answer questions like:
- Does trainer_feedback over-focus on the most data-bottlenecked job?
- Do some jobs get starved?
- How does trainer_feedback_weight change selection share?
- How different are fifo_static, coordinator_adaptive, and trainer_feedback?

Outputs
-------
Prints, per mode:
- selection count per job
- selection share per job
- max consecutive skips per job
"""

from __future__ import annotations

from collections import defaultdict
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


def simulate(
    *,
    mode: str,
    trainer_feedback_weight: float,
    bottlenecks: dict[str, float],
    base_priorities: dict[str, float],
    iterations: int,
) -> None:
    jobs = {job_id: FakeJob(job_id=job_id) for job_id in bottlenecks.keys()}
    metrics = {
        job_id: FakeJobMetrics(data_bottleneck_percent=b)
        for job_id, b in bottlenecks.items()
    }

    pending_tasks: list[FakeTaskState] = []
    next_batch_idx: dict[str, int] = defaultdict(int)
    created_at_ms = 0

    # Start with one pending task per job.
    for job_id, priority in base_priorities.items():
        pending_tasks.append(
            make_task(
                job_id=job_id,
                batch_index=next_batch_idx[job_id],
                priority=priority,
                created_at_ms=created_at_ms,
            )
        )
        next_batch_idx[job_id] += 1
        created_at_ms += 1

    store = FakeStore(jobs, metrics, pending_tasks)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            scheduling_mode=mode,
            trainer_feedback_weight=trainer_feedback_weight,
        )
    )

    selection_counts: dict[str, int] = defaultdict(int)
    current_skip_run: dict[str, int] = defaultdict(int)
    max_skip_run: dict[str, int] = defaultdict(int)

    for _ in range(iterations):
        chosen = scheduler.choose_next_task_for_worker(worker_id="w0", store=store)
        assert chosen is not None

        chosen_job = chosen.task.batch_spec.job_id
        selection_counts[chosen_job] += 1

        for job_id in jobs.keys():
            if job_id == chosen_job:
                current_skip_run[job_id] = 0
            else:
                current_skip_run[job_id] += 1
                if current_skip_run[job_id] > max_skip_run[job_id]:
                    max_skip_run[job_id] = current_skip_run[job_id]

        # Remove chosen task.
        store._pending_tasks.remove(chosen)

        # Replenish same job with a fresh task to keep pressure steady.
        store._pending_tasks.append(
            make_task(
                job_id=chosen_job,
                batch_index=next_batch_idx[chosen_job],
                priority=base_priorities[chosen_job],
                created_at_ms=created_at_ms,
            )
        )
        next_batch_idx[chosen_job] += 1
        created_at_ms += 1

    print(f"\nmode={mode} trainer_feedback_weight={trainer_feedback_weight}")
    total = sum(selection_counts.values())
    for job_id in jobs.keys():
        count = selection_counts[job_id]
        share = count / max(total, 1)
        print(
            f"  job={job_id:10s} "
            f"bottleneck={bottlenecks[job_id]:.3f} "
            f"base_priority={base_priorities[job_id]:.1f} "
            f"selected={count:5d} "
            f"share={share:.3f} "
            f"max_consecutive_skips={max_skip_run[job_id]}"
        )


def main() -> None:
    iterations = 5000

    print("=== scheduler fairness / starvation benchmark ===")
    print(f"iterations={iterations}")

    # Case 1: equal priorities, very different bottlenecks.
    print("\n--- case: equal priorities, different bottlenecks ---")
    bottlenecks = {
        "fast": 0.95,
        "med": 0.50,
        "slow": 0.10,
    }
    base_priorities = {
        "fast": 50.0,
        "med": 50.0,
        "slow": 50.0,
    }
    for mode in ("fifo_static", "coordinator_adaptive", "trainer_feedback"):
        simulate(
            mode=mode,
            trainer_feedback_weight=100.0,
            bottlenecks=bottlenecks,
            base_priorities=base_priorities,
            iterations=iterations,
        )

    # Case 2: high base priority competes with high trainer feedback.
    print("\n--- case: priority vs trainer feedback tradeoff ---")
    bottlenecks = {
        "starved": 0.95,
        "favored": 0.10,
    }
    base_priorities = {
        "starved": 30.0,
        "favored": 70.0,
    }
    for weight in (0.0, 10.0, 50.0, 100.0, 200.0):
        simulate(
            mode="trainer_feedback",
            trainer_feedback_weight=weight,
            bottlenecks=bottlenecks,
            base_priorities=base_priorities,
            iterations=iterations,
        )


if __name__ == "__main__":
    main()