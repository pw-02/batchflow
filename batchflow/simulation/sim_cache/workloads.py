from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from batchflow.simulation.sim_cache.sim_types import BatchRequest, JobRequestEvent, JobSpec

@dataclass(frozen=True)
class ThroughputWorkload:
    name: str
    jobs: dict[str, JobSpec]
    job_requests: dict[str, tuple[BatchRequest, ...]]


def build_oracle_request_index(
    job_requests: dict[str, tuple[BatchRequest, ...]],
) -> dict[str, list[tuple[str, int]]]:
    """
    For each batch_key, record the future consumers as (job_id, request_index).
    """
    by_key: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for job_id, reqs in job_requests.items():
        for idx, req in enumerate(reqs):
            by_key[req.batch_key].append((job_id, idx))
    return dict(by_key)


def perfect_overlap_two_jobs() -> ThroughputWorkload:
    jobs = {
        "fast_job": JobSpec(
            job_id="fast_job",
            batch_size=128,
            compute_time_sec=0.03,
            miss_data_time_sec=0.30,
            hit_data_time_sec=0.02,
        ),
        "slow_job": JobSpec(
            job_id="slow_job",
            batch_size=128,
            compute_time_sec=0.20,
            miss_data_time_sec=0.30,
            hit_data_time_sec=0.02,
        ),
    }

    n = 100
    reqs_a = tuple(
        BatchRequest(job_id="fast_job", batch_key=f"shared_{i}", size_bytes=8 * 1024 * 1024)
        for i in range(n)
    )
    reqs_b = tuple(
        BatchRequest(job_id="slow_job", batch_key=f"shared_{i}", size_bytes=8 * 1024 * 1024)
        for i in range(n)
    )

    return ThroughputWorkload(
        name="perfect_overlap_two_jobs",
        jobs=jobs,
        job_requests={
            "fast_job": reqs_a,
            "slow_job": reqs_b,
        },
    )


def staggered_overlap_two_jobs() -> ThroughputWorkload:
    jobs = {
        "fast_job": JobSpec(
            job_id="fast_job",
            batch_size=128,
            compute_time_sec=0.02,
            miss_data_time_sec=0.30,
            hit_data_time_sec=0.02,
        ),
        "slow_job": JobSpec(
            job_id="slow_job",
            batch_size=128,
            compute_time_sec=0.15,
            miss_data_time_sec=0.30,
            hit_data_time_sec=0.02,
        ),
    }

    n = 120
    reqs_a = tuple(
        BatchRequest(job_id="fast_job", batch_key=f"shared_{i}", size_bytes=8 * 1024 * 1024)
        for i in range(n)
    )
    reqs_b = tuple(
        BatchRequest(job_id="slow_job", batch_key=f"shared_{i}", size_bytes=8 * 1024 * 1024)
        for i in range(n)
    )

    return ThroughputWorkload(
        name="staggered_overlap_two_jobs",
        jobs=jobs,
        job_requests={
            "fast_job": reqs_a,
            "slow_job": reqs_b,
        },
    )


def partial_overlap_three_jobs() -> ThroughputWorkload:
    jobs = {
        "data_starved": JobSpec(
            job_id="data_starved",
            batch_size=128,
            compute_time_sec=0.02,
            miss_data_time_sec=0.40,
            hit_data_time_sec=0.02,
        ),
        "balanced": JobSpec(
            job_id="balanced",
            batch_size=128,
            compute_time_sec=0.10,
            miss_data_time_sec=0.20,
            hit_data_time_sec=0.02,
        ),
        "compute_heavy": JobSpec(
            job_id="compute_heavy",
            batch_size=128,
            compute_time_sec=0.25,
            miss_data_time_sec=0.15,
            hit_data_time_sec=0.02,
        ),
    }

    shared = 60
    unique = 40

    reqs_data_starved = []
    reqs_balanced = []
    reqs_compute_heavy = []

    for i in range(shared):
        key = f"shared_{i}"
        reqs_data_starved.append(BatchRequest("data_starved", key, 8 * 1024 * 1024))
        reqs_balanced.append(BatchRequest("balanced", key, 8 * 1024 * 1024))
        reqs_compute_heavy.append(BatchRequest("compute_heavy", key, 8 * 1024 * 1024))

    for i in range(unique):
        reqs_data_starved.append(BatchRequest("data_starved", f"ds_unique_{i}", 8 * 1024 * 1024))
        reqs_balanced.append(BatchRequest("balanced", f"bal_unique_{i}", 8 * 1024 * 1024))
        reqs_compute_heavy.append(BatchRequest("compute_heavy", f"ch_unique_{i}", 8 * 1024 * 1024))

    return ThroughputWorkload(
        name="partial_overlap_three_jobs",
        jobs=jobs,
        job_requests={
            "data_starved": tuple(reqs_data_starved),
            "balanced": tuple(reqs_balanced),
            "compute_heavy": tuple(reqs_compute_heavy),
        },
    )


def no_overlap_two_jobs() -> ThroughputWorkload:
    jobs = {
        "job_a": JobSpec(
            job_id="job_a",
            batch_size=128,
            compute_time_sec=0.05,
            miss_data_time_sec=0.25,
            hit_data_time_sec=0.02,
        ),
        "job_b": JobSpec(
            job_id="job_b",
            batch_size=128,
            compute_time_sec=0.20,
            miss_data_time_sec=0.25,
            hit_data_time_sec=0.02,
        ),
    }

    n = 100
    reqs_a = tuple(
        BatchRequest(job_id="job_a", batch_key=f"a_only_{i}", size_bytes=8 * 1024 * 1024)
        for i in range(n)
    )
    reqs_b = tuple(
        BatchRequest(job_id="job_b", batch_key=f"b_only_{i}", size_bytes=8 * 1024 * 1024)
        for i in range(n)
    )

    return ThroughputWorkload(
        name="no_overlap_two_jobs",
        jobs=jobs,
        job_requests={
            "job_a": reqs_a,
            "job_b": reqs_b,
        },
    )


def all_workloads() -> tuple[ThroughputWorkload, ...]:
    return (
        perfect_overlap_two_jobs(),
        staggered_overlap_two_jobs(),
        partial_overlap_three_jobs(),
        no_overlap_two_jobs(),
    )