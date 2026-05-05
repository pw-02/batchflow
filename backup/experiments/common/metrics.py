from __future__ import annotations

from typing import Any


def avg(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def total(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return 0.0
    return float(sum(vals))


def throughput_from_rows(rows: list[dict[str, Any]]) -> tuple[float, float, float]:
    """
    Returns:
        total_time_sec, batches_per_sec, samples_per_sec
    """
    if not rows:
        return 0.0, 0.0, 0.0

    total_time_sec = total(rows, "step_time_sec")
    if total_time_sec <= 0.0:
        return 0.0, 0.0, 0.0

    total_batches = len(rows)
    total_samples = sum(int(r.get("batch_size", 0)) for r in rows)

    batches_per_sec = total_batches / total_time_sec
    samples_per_sec = total_samples / total_time_sec
    return float(total_time_sec), float(batches_per_sec), float(samples_per_sec)


def data_to_compute_ratio(
    avg_data_time_sec: float,
    avg_compute_time_sec: float,
) -> float:
    return float(avg_data_time_sec / max(avg_compute_time_sec, 1e-12))


def data_bottleneck_percent(
    avg_data_time_sec: float,
    avg_compute_time_sec: float,
) -> float:
    denom = avg_data_time_sec + avg_compute_time_sec
    return float(avg_data_time_sec / max(denom, 1e-12))


def build_data_bottleneck_metrics(
    *,
    avg_data_time_sec: float,
    avg_compute_time_sec: float,
) -> dict[str, float]:
    return {
        "data_to_compute_ratio": data_to_compute_ratio(
            avg_data_time_sec=avg_data_time_sec,
            avg_compute_time_sec=avg_compute_time_sec,
        ),
        "data_bottleneck_percent": data_bottleneck_percent(
            avg_data_time_sec=avg_data_time_sec,
            avg_compute_time_sec=avg_compute_time_sec,
        ),
    }


def build_aggregate_summary(
    *,
    system_name: str,
    job_specs: list[Any],
    results: dict[str, Any],
    config: Any,
) -> dict[str, Any]:
    """
    Expects:
    - each job_spec has job_name and simulated_compute_time_s
    - each result has summary_row
    """
    per_job_summaries = [results[js.job_name].summary_row for js in job_specs]

    total_samples_per_sec = sum(float(r["samples_per_sec"]) for r in per_job_summaries)
    mean_job_samples_per_sec = total_samples_per_sec / max(1, len(per_job_summaries))

    mean_job_avg_data_time_sec = (
        sum(float(r["avg_data_time_sec"]) for r in per_job_summaries) / max(1, len(per_job_summaries))
    )
    mean_job_avg_compute_time_sec = (
        sum(float(r["avg_compute_time_sec"]) for r in per_job_summaries) / max(1, len(per_job_summaries))
    )
    mean_job_avg_step_time_sec = (
        sum(float(r["avg_step_time_sec"]) for r in per_job_summaries) / max(1, len(per_job_summaries))
    )
    mean_job_avg_batchflow_coordinator_wait_total_time_sec = (
        sum(float(r.get("avg_batchflow_coordinator_wait_total_time_sec", 0.0)) for r in per_job_summaries)
        / max(1, len(per_job_summaries))
    )

    bottleneck_metrics = build_data_bottleneck_metrics(
        avg_data_time_sec=mean_job_avg_data_time_sec,
        avg_compute_time_sec=mean_job_avg_compute_time_sec,
    )

    fast_job = min(job_specs, key=lambda x: x.simulated_compute_time_s)
    slow_job = max(job_specs, key=lambda x: x.simulated_compute_time_s)

    fast_job_sps = float(results[fast_job.job_name].summary_row["samples_per_sec"])
    slow_job_sps = float(results[slow_job.job_name].summary_row["samples_per_sec"])

    return {
        "mode": system_name,
        "num_jobs": len(job_specs),
        "total_samples_per_sec": total_samples_per_sec,
        "mean_job_samples_per_sec": mean_job_samples_per_sec,
        "mean_job_avg_data_time_sec": mean_job_avg_data_time_sec,
        "mean_job_avg_compute_time_sec": mean_job_avg_compute_time_sec,
        "mean_job_avg_step_time_sec": mean_job_avg_step_time_sec,
        "mean_job_avg_batchflow_coordinator_wait_total_time_sec": (
            mean_job_avg_batchflow_coordinator_wait_total_time_sec
        ),
        "fast_job_name": fast_job.job_name,
        "fast_job_simulated_compute_time_s": fast_job.simulated_compute_time_s,
        "fast_job_samples_per_sec": fast_job_sps,
        "slow_job_name": slow_job.job_name,
        "slow_job_simulated_compute_time_s": slow_job.simulated_compute_time_s,
        "slow_job_samples_per_sec": slow_job_sps,
        "system": system_name,
        "batchflow_worker_count": (
            getattr(config, "total_batchflow_workers", 0)
            if "batchflow" in system_name
            else 0
        ),
        "transform_name": getattr(config, "transform_name", ""),
        "scheduler_mode": (
            getattr(config, "scheduler_mode", "n/a")
            if "batchflow" in system_name
            else "n/a"
        ),
        **bottleneck_metrics,
    }