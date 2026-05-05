from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Iterable

from omegaconf import OmegaConf


JOB_SUMMARY_PREFERRED_COLUMN_ORDER = [
    "system_name",
    "workload_name",
    "job_name",
    "run_id",
    "run_timestamp",
    "num_jobs",

    "mode",
    "steps_completed",
    "total_time_sec",
    "samples_per_sec",
    "batches_per_sec",

    "avg_step_time_sec",
    "avg_data_time_sec",
    "avg_compute_time_sec",
    "data_to_compute_ratio",
    "data_bottleneck_percent",

    "avg_h2d_time_sec",
    "avg_forward_time_sec",
    "avg_backward_time_sec",
    "avg_optimizer_step_time_sec",

    "avg_baseline_io_time_sec",
    "avg_baseline_decode_time_sec",
    "avg_baseline_transform_time_sec",

    "avg_batchflow_worker_io_time_sec",
    "avg_batchflow_worker_decode_time_sec",
    "avg_batchflow_worker_transform_time_sec",
    "avg_batchflow_worker_stack_time_sec",
    "avg_batchflow_worker_serialize_time_sec",

    "avg_batchflow_fetch_time_sec",
    "avg_batchflow_coordinator_rpc_time_sec",
    "avg_batchflow_coordinator_sleep_time_sec",
    "avg_batchflow_coordinator_wait_total_time_sec",
    "avg_batchflow_coordinator_pending_polls",

    "avg_trainer_decode_time_sec",
    "avg_trainer_pin_time_sec",
    "avg_prefetch_queue_size_before_put",
    "avg_trainer_queue_size_after_get",
    "avg_trainer_queue_empty_events",

    "device",
    "use_amp",

    "model_name",
    "batchflow_dataset_id",
    "pytorch_dataset_name",
    "pytorch_dataset_uri",
    "pytorch_split",
    "pytorch_transform_name",
    "pytorch_batch_size",

    "aggregate_samples_per_sec",
    "aggregate_batches_per_sec",
    "mean_samples_per_sec_per_job",
    "mean_batches_per_sec_per_job",
]


PER_STEP_METRICS_PREFERRED_COLUMN_ORDER = [
    "step",
    "warmup",
    "batch_size",
    "loss",

    "step_time_sec",
    "data_time_sec",
    "compute_time_sec",
    "h2d_time_sec",
    "forward_time_sec",
    "backward_time_sec",
    "optimizer_step_time_sec",

    "samples_per_sec",
    "rolling_samples_per_sec",
    "avg_step_time_sec",
    "avg_data_time_sec",
    "avg_compute_time_sec",

    "data_bottleneck_percent",
    "avg_data_bottleneck_percent",

    "baseline_io_time_sec",
    "baseline_decode_time_sec",
    "baseline_transform_time_sec",

    "batchflow_worker_io_time_sec",
    "batchflow_worker_decode_time_sec",
    "batchflow_worker_transform_time_sec",
    "batchflow_worker_stack_time_sec",
    "batchflow_worker_serialize_time_sec",

    "batchflow_fetch_time_sec",
    "batchflow_coordinator_rpc_time_sec",
    "batchflow_coordinator_sleep_time_sec",
    "batchflow_coordinator_wait_total_time_sec",
    "batchflow_coordinator_pending_polls",

    "trainer_decode_time_sec",
    "trainer_pin_time_sec",
    "prefetch_queue_size_before_put",
    "trainer_queue_size_after_get",
    "trainer_queue_empty_events",

    "batch_index",
    "batch_id",
    "job_id",

    "elapsed_time_sec",
    "simulated_compute_time_s",
    "device",
    "use_amp",
]


def _sanitize_filename(value: str) -> str:
    safe = "".join(
        ch if ch.isalnum() or ch in ("-", "_", ".") else "_"
        for ch in value
    )
    return safe.strip("_") or "job"


def per_step_metrics_path_for_job(
    *,
    workload_dir: Path,
    job_name: str,
) -> Path:
    return workload_dir / f"per_step_metrics_{_sanitize_filename(job_name)}.csv"


def steps_path_for_job(
    *,
    workload_dir: Path,
    job_name: str,
) -> Path:
    """
    Backwards-compatible alias.

    New code should use per_step_metrics_path_for_job(...).
    """
    return per_step_metrics_path_for_job(
        workload_dir=workload_dir,
        job_name=job_name,
    )


def _collect_fieldnames(rows: Iterable[dict[str, Any]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()

    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    return fieldnames


def _order_fieldnames(
    fieldnames: list[str],
    preferred_order: list[str] | None = None,
) -> list[str]:
    if not preferred_order:
        return fieldnames

    preferred = [
        field
        for field in preferred_order
        if field in fieldnames
    ]
    remaining = [
        field
        for field in fieldnames
        if field not in preferred
    ]

    return preferred + remaining


def write_rows_csv(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    preferred_order: list[str] | None = None,
) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = _collect_fieldnames(rows)
    fieldnames = _order_fieldnames(fieldnames, preferred_order)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)


def read_rows_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def append_rows_csv(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    preferred_order: list[str] | None = None,
) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows = read_rows_csv(path)
    all_rows = existing_rows + rows

    write_rows_csv(
        path,
        all_rows,
        preferred_order=preferred_order,
    )


def append_row_csv(
    path: Path,
    row: dict[str, Any],
    *,
    preferred_order: list[str] | None = None,
) -> None:
    append_rows_csv(
        path,
        [row],
        preferred_order=preferred_order,
    )


class PerStepMetricsWriter:
    def __init__(
        self,
        *,
        path: Path,
        flush_every_steps: int = 10,
    ) -> None:
        self.path = path
        self.flush_every_steps = max(1, int(flush_every_steps))
        self._buffer: list[dict[str, Any]] = []

    def write_step(self, row: dict[str, Any]) -> None:
        self.write(row)

    def write(self, row: dict[str, Any]) -> None:
        self._buffer.append(dict(row))

        if len(self._buffer) >= self.flush_every_steps:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return

        append_rows_csv(
            self.path,
            self._buffer,
            preferred_order=PER_STEP_METRICS_PREFERRED_COLUMN_ORDER,
        )

        self._buffer.clear()

    def close(self) -> None:
        self.flush()


class CsvStepWriter(PerStepMetricsWriter):
    """
    Backwards-compatible alias.

    New code should use PerStepMetricsWriter.
    """


def _to_float(
    row: dict[str, Any],
    key: str,
    default: float = 0.0,
) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _avg_csv(
    rows: list[dict[str, Any]],
    key: str,
) -> float:
    if not rows:
        return 0.0

    return sum(_to_float(row, key) for row in rows) / len(rows)


def build_job_summary_from_per_step_metrics(
    *,
    path: Path,
    mode: str,
    warmup_steps: int,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = read_rows_csv(path)
    measured_rows = rows[warmup_steps:] if len(rows) > warmup_steps else rows

    total_time_sec = sum(
        _to_float(row, "step_time_sec")
        for row in measured_rows
    )
    total_samples = sum(
        _to_float(row, "batch_size")
        for row in measured_rows
    )

    avg_data_time_sec = _avg_csv(measured_rows, "data_time_sec")
    avg_compute_time_sec = _avg_csv(measured_rows, "compute_time_sec")

    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "measured_steps": len(measured_rows),
        "warmup_steps": warmup_steps,
        "total_time_sec": total_time_sec,
        "samples_per_sec": total_samples / max(total_time_sec, 1e-12),
        "batches_per_sec": len(measured_rows) / max(total_time_sec, 1e-12),

        "avg_step_time_sec": _avg_csv(measured_rows, "step_time_sec"),
        "avg_data_time_sec": avg_data_time_sec,
        "avg_compute_time_sec": avg_compute_time_sec,
        "data_to_compute_ratio": avg_data_time_sec / max(avg_compute_time_sec, 1e-12),
        "data_bottleneck_percent": avg_data_time_sec
        / max(avg_data_time_sec + avg_compute_time_sec, 1e-12),

        "avg_h2d_time_sec": _avg_csv(measured_rows, "h2d_time_sec"),
        "avg_forward_time_sec": _avg_csv(measured_rows, "forward_time_sec"),
        "avg_backward_time_sec": _avg_csv(measured_rows, "backward_time_sec"),
        "avg_optimizer_step_time_sec": _avg_csv(
            measured_rows,
            "optimizer_step_time_sec",
        ),

        "avg_baseline_io_time_sec": _avg_csv(measured_rows, "baseline_io_time_sec"),
        "avg_baseline_decode_time_sec": _avg_csv(
            measured_rows,
            "baseline_decode_time_sec",
        ),
        "avg_baseline_transform_time_sec": _avg_csv(
            measured_rows,
            "baseline_transform_time_sec",
        ),

        "avg_batchflow_worker_io_time_sec": _avg_csv(
            measured_rows,
            "batchflow_worker_io_time_sec",
        ),
        "avg_batchflow_worker_decode_time_sec": _avg_csv(
            measured_rows,
            "batchflow_worker_decode_time_sec",
        ),
        "avg_batchflow_worker_transform_time_sec": _avg_csv(
            measured_rows,
            "batchflow_worker_transform_time_sec",
        ),
        "avg_batchflow_worker_stack_time_sec": _avg_csv(
            measured_rows,
            "batchflow_worker_stack_time_sec",
        ),
        "avg_batchflow_worker_serialize_time_sec": _avg_csv(
            measured_rows,
            "batchflow_worker_serialize_time_sec",
        ),

        "avg_batchflow_fetch_time_sec": _avg_csv(
            measured_rows,
            "batchflow_fetch_time_sec",
        ),
        "avg_batchflow_coordinator_rpc_time_sec": _avg_csv(
            measured_rows,
            "batchflow_coordinator_rpc_time_sec",
        ),
        "avg_batchflow_coordinator_sleep_time_sec": _avg_csv(
            measured_rows,
            "batchflow_coordinator_sleep_time_sec",
        ),
        "avg_batchflow_coordinator_wait_total_time_sec": _avg_csv(
            measured_rows,
            "batchflow_coordinator_wait_total_time_sec",
        ),
        "avg_batchflow_coordinator_pending_polls": _avg_csv(
            measured_rows,
            "batchflow_coordinator_pending_polls",
        ),

        "avg_trainer_decode_time_sec": _avg_csv(
            measured_rows,
            "trainer_decode_time_sec",
        ),
        "avg_trainer_pin_time_sec": _avg_csv(
            measured_rows,
            "trainer_pin_time_sec",
        ),
        "avg_prefetch_queue_size_before_put": _avg_csv(
            measured_rows,
            "prefetch_queue_size_before_put",
        ),
        "avg_trainer_queue_size_after_get": _avg_csv(
            measured_rows,
            "trainer_queue_size_after_get",
        ),
        "avg_trainer_queue_empty_events": _avg_csv(
            measured_rows,
            "trainer_queue_empty_events",
        ),
    }

    if rows:
        last_row = rows[-1]
        summary["device"] = last_row.get("device", "cpu")
        summary["use_amp"] = int(float(last_row.get("use_amp", 0) or 0))

    if extra_summary:
        summary.update(extra_summary)

    return summary


def build_summary_from_steps_csv(
    *,
    path: Path,
    mode: str,
    warmup_steps: int,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Backwards-compatible alias.

    New code should use build_job_summary_from_per_step_metrics(...).
    """
    return build_job_summary_from_per_step_metrics(
        path=path,
        mode=mode,
        warmup_steps=warmup_steps,
        extra_summary=extra_summary,
    )


class ExperimentReporter:
    def __init__(
        self,
        *,
        results_dir: Path,
        workload_name: str,
        system_name: str,
        cfg,
        run_id: str,
        run_timestamp: str,
    ) -> None:
        self.results_dir = results_dir
        self.workload_name = workload_name
        self.system_name = system_name
        self.cfg = cfg
        self.run_id = run_id
        self.run_timestamp = run_timestamp

        self.run_dir = (
            self.results_dir
            / self.workload_name
            / self.system_name
            / self.run_id
        )
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.workload_dir = self.run_dir

        self.single_job_history_path = (
            self.results_dir / "single_job_summary_history.csv"
        )
        self.multi_job_history_path = (
            self.results_dir / "multi_job_summary_history.csv"
        )

    def save_resolved_config(self) -> None:
        config_path = self.run_dir / "resolved_config.yaml"
        OmegaConf.save(config=self.cfg, f=str(config_path), resolve=True)

    def _run_metadata(
        self,
        *,
        num_jobs: int,
    ) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "workload_name": self.workload_name,
            "run_id": self.run_id,
            "run_timestamp": self.run_timestamp,
            "num_jobs": num_jobs,
        }

    def _job_metadata(
        self,
        job,
        *,
        num_jobs: int,
    ) -> dict[str, Any]:
        return {
            **self._run_metadata(num_jobs=num_jobs),
            "job_name": job.name,
            "model_name": job.model_name,
            "batchflow_dataset_id": job.batchflow.dataset_id,
            "pytorch_dataset_name": job.pytorch.dataset_name,
            "pytorch_dataset_uri": job.pytorch.dataset_uri,
            "pytorch_split": job.pytorch.split,
            "pytorch_transform_name": job.pytorch.transform_name,
            "pytorch_batch_size": job.pytorch.batch_size,
        }

    def write_summaries_from_step_files(
        self,
        *,
        jobs,
        mode: str,
    ) -> None:
        num_jobs = len(jobs)
        job_summary_rows: list[dict[str, Any]] = []

        for job in jobs:
            metrics_path = per_step_metrics_path_for_job(
                workload_dir=self.run_dir,
                job_name=job.name,
            )

            summary_row = build_job_summary_from_per_step_metrics(
                path=metrics_path,
                mode=mode,
                warmup_steps=job.warmup_steps,
                extra_summary=self._job_metadata(
                    job,
                    num_jobs=num_jobs,
                ),
            )

            job_summary_rows.append(summary_row)

        write_rows_csv(
            self.run_dir / "job_summary.csv",
            job_summary_rows,
            preferred_order=JOB_SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        if num_jobs == 1:
            append_row_csv(
                self.single_job_history_path,
                job_summary_rows[0],
                preferred_order=JOB_SUMMARY_PREFERRED_COLUMN_ORDER,
            )
            return

        aggregate_summary = self._build_aggregate_summary(
            job_summary_rows=job_summary_rows,
            num_jobs=num_jobs,
        )

        write_rows_csv(
            self.run_dir / "aggregate_summary.csv",
            [aggregate_summary],
            preferred_order=JOB_SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        append_row_csv(
            self.multi_job_history_path,
            aggregate_summary,
            preferred_order=JOB_SUMMARY_PREFERRED_COLUMN_ORDER,
        )

    def _build_aggregate_summary(
        self,
        *,
        job_summary_rows: list[dict[str, Any]],
        num_jobs: int,
    ) -> dict[str, Any]:
        aggregate_samples_per_sec = sum(
            float(row.get("samples_per_sec", 0.0) or 0.0)
            for row in job_summary_rows
        )
        aggregate_batches_per_sec = sum(
            float(row.get("batches_per_sec", 0.0) or 0.0)
            for row in job_summary_rows
        )

        return {
            **self._run_metadata(num_jobs=num_jobs),
            "aggregate_samples_per_sec": aggregate_samples_per_sec,
            "aggregate_batches_per_sec": aggregate_batches_per_sec,
            "mean_samples_per_sec_per_job": (
                aggregate_samples_per_sec / max(1, num_jobs)
            ),
            "mean_batches_per_sec_per_job": (
                aggregate_batches_per_sec / max(1, num_jobs)
            ),
        }