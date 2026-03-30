from __future__ import annotations

import csv
import time
from pathlib import Path

from batchflow.simulation.sim_cache.policies import default_policies
from  batchflow.simulation.sim_cache.simulator import ThroughputCacheSimulator
from  batchflow.simulation.sim_cache.workloads import all_workloads


def mib(n: int) -> float:
    return n / (1024 * 1024)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    ensure_parent(path)
    if not rows:
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summary_row(
    *,
    workload_name: str,
    capacity_bytes: int,
    result,
    jobs,
    run_id: str,
    run_timestamp: str,
) -> dict:
    return {
        "run_id": run_id,
        "run_timestamp": run_timestamp,
        "workload_name": workload_name,
        "policy_name": result.policy_name,
        "capacity_bytes": capacity_bytes,
        "capacity_mib": mib(capacity_bytes),
        "total_time_sec": result.total_time_sec,
        "total_requests": result.stats.total_requests,
        "total_hits": result.stats.total_hits,
        "total_misses": result.stats.total_misses,
        "hit_rate": result.stats.hit_rate(),
        "total_insertions": result.stats.total_insertions,
        "total_evictions": result.stats.total_evictions,
        "total_bytes_inserted": result.stats.total_bytes_inserted,
        "total_bytes_evicted": result.stats.total_bytes_evicted,
        "total_saved_data_time_sec": result.stats.total_saved_data_time_sec,
        "total_samples_per_sec": result.total_samples_per_sec(jobs),
        "final_cache_entries": result.final_cache_entries,
        "final_cache_bytes": result.final_cache_bytes,
        "final_cache_mib": mib(result.final_cache_bytes),
    }


def per_job_rows(
    *,
    workload_name: str,
    capacity_bytes: int,
    result,
    jobs,
    run_id: str,
    run_timestamp: str,
) -> list[dict]:
    rows: list[dict] = []
    for job_id, js in sorted(result.per_job_stats.items()):
        job = jobs[job_id]
        rows.append(
            {
                "run_id": run_id,
                "run_timestamp": run_timestamp,
                "workload_name": workload_name,
                "policy_name": result.policy_name,
                "capacity_bytes": capacity_bytes,
                "capacity_mib": mib(capacity_bytes),
                "job_id": job_id,
                "batch_size": job.batch_size,
                "compute_time_sec": job.compute_time_sec,
                "miss_data_time_sec": job.miss_data_time_sec,
                "hit_data_time_sec": job.hit_data_time_sec,
                "requests": js.requests,
                "hits": js.hits,
                "misses": js.misses,
                "hit_rate": js.hit_rate(),
                "steps_completed": js.steps_completed,
                "total_compute_time_sec": js.total_compute_time_sec,
                "total_data_time_sec": js.total_data_time_sec,
                "total_step_time_sec": js.total_step_time_sec,
                "total_saved_data_time_sec": js.total_saved_data_time_sec,
                "avg_compute_time_sec": js.avg_compute_time_sec(),
                "avg_data_time_sec": js.avg_data_time_sec(),
                "data_bottleneck_percent": js.data_bottleneck_percent(),
                "samples_per_sec": js.samples_per_sec(job.batch_size),
            }
        )
    return rows


def print_result(result, jobs) -> None:
    print(
        f"    policy={result.policy_name:28s} "
        f"total_sps={result.total_samples_per_sec(jobs):8.2f} "
        f"hit_rate={result.stats.hit_rate():6.3f} "
        f"saved_data_s={result.stats.total_saved_data_time_sec:8.2f} "
        f"evictions={result.stats.total_evictions:4d}"
    )
    for job_id, js in sorted(result.per_job_stats.items()):
        print(
            f"      job={job_id:14s} "
            f"sps={js.samples_per_sec(jobs[job_id].batch_size):8.2f} "
            f"hit_rate={js.hit_rate():6.3f} "
            f"avg_data={js.avg_data_time_sec():6.3f}s "
            f"avg_compute={js.avg_compute_time_sec():6.3f}s "
            f"bottleneck={js.data_bottleneck_percent():6.3f}"
        )


def main() -> None:
    workloads = all_workloads()
    policies = default_policies()

    capacities = [
        8 * 1024 * 1024,
        32 * 1024 * 1024,
        128 * 1024 * 1024,
        256 * 1024 * 1024,
    ]

    out_dir = Path("results") / "throughput_cache_sim"
    summary_csv = out_dir / "summary.csv"
    per_job_csv = out_dir / "per_job.csv"

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    summary_rows: list[dict] = []
    per_job_all_rows: list[dict] = []

    for workload in workloads:
        print(f"\n=== workload: {workload.name} ===")
        for capacity in capacities:
            print(f"  capacity={mib(capacity):.1f} MiB")
            for policy in policies:
                sim = ThroughputCacheSimulator(
                    workload=workload,
                    policy=policy,
                    capacity_bytes=capacity,
                )
                result = sim.run()

                print_result(result, workload.jobs)

                summary_rows.append(
                    summary_row(
                        workload_name=workload.name,
                        capacity_bytes=capacity,
                        result=result,
                        jobs=workload.jobs,
                        run_id=run_id,
                        run_timestamp=run_timestamp,
                    )
                )
                per_job_all_rows.extend(
                    per_job_rows(
                        workload_name=workload.name,
                        capacity_bytes=capacity,
                        result=result,
                        jobs=workload.jobs,
                        run_id=run_id,
                        run_timestamp=run_timestamp,
                    )
                )

    write_csv(summary_csv, summary_rows)
    write_csv(per_job_csv, per_job_all_rows)

    print("\nWrote:")
    print(f"  {summary_csv}")
    print(f"  {per_job_csv}")


if __name__ == "__main__":
    main()