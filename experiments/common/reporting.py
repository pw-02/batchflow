from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from experiments.common.metrics import build_data_bottleneck_metrics


SUMMARY_PREFERRED_COLUMN_ORDER = [
    "system_name",
    "workload_name",
    "job_name",
    "run_id",
    "run_timestamp",
    "num_jobs",
    "steps_completed",
    "total_time_sec",
    "samples_per_sec",
    "batches_per_sec",
    "avg_step_time_sec",
    "avg_data_time_sec",
    "avg_compute_time_sec",
    "data_to_compute_ratio",
    "data_bottleneck_percent",
    "aggregate_samples_per_sec",
    "aggregate_batches_per_sec",
    "mean_samples_per_sec_per_job",
    "mean_batches_per_sec_per_job",
]

STEP_PREFERRED_COLUMN_ORDER = [
    "system_name",
    "workload_name",
    "job_name",
    "run_id",
    "run_timestamp",
    "num_jobs",
    "step",
    "global_step",
    "warmup",
    "step_time_sec",
    "data_time_sec",
    "compute_time_sec",
    "samples_per_sec",
    "batches_per_sec",
]


def _sanitize_filename(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in name)
    return safe.strip("_") or "run"


def _collect_fieldnames(rows: list[dict[str, Any]]) -> list[str]:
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

    preferred = [f for f in preferred_order if f in fieldnames]
    remaining = [f for f in fieldnames if f not in preferred]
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

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_row_csv(
    path: Path,
    row: dict[str, Any],
    *,
    preferred_order: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists()

    fieldnames = list(row.keys())
    fieldnames = _order_fieldnames(fieldnames, preferred_order)

    if file_exists:
        with path.open("r", newline="") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)

        if existing_header:
            merged = list(existing_header)
            for key in fieldnames:
                if key not in merged:
                    merged.append(key)

            merged = _order_fieldnames(merged, preferred_order)

            if merged != existing_header:
                with path.open("r", newline="") as f:
                    reader = csv.DictReader(f)
                    existing_rows = list(reader)

                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=merged, extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(existing_rows)

                fieldnames = merged
            else:
                fieldnames = existing_header

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def read_rows_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def _to_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        return float(row.get(key, default))
    except (TypeError, ValueError):
        return default


def _avg_csv(rows: list[dict[str, Any]], key: str) -> float:
    if not rows:
        return 0.0

    return sum(_to_float(row, key) for row in rows) / len(rows)


class CsvStepWriter:
    def __init__(
        self,
        *,
        path: Path,
        base_meta: dict[str, Any],
        job_name: str,
        flush_every_steps: int = 10,
    ) -> None:
        self.path = path
        self.base_meta = dict(base_meta)
        self.job_name = job_name
        self.flush_every_steps = max(1, int(flush_every_steps))
        self.buffer: list[dict[str, Any]] = []

    def write_step(self, row: dict[str, Any]) -> None:
        out = dict(row)
        out.update(self.base_meta)
        out["job_name"] = self.job_name

        self.buffer.append(out)

        if len(self.buffer) >= self.flush_every_steps:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return

        for row in self.buffer:
            append_row_csv(
                self.path,
                row,
                preferred_order=STEP_PREFERRED_COLUMN_ORDER,
            )

        self.buffer.clear()

    def close(self) -> None:
        self.flush()


def build_summary_from_steps_csv(
    *,
    path: Path,
    mode: str,
    warmup_steps: int,
    extra_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rows = read_rows_csv(path)
    valid_rows = rows[warmup_steps:] if len(rows) > warmup_steps else rows

    total_time_sec = sum(_to_float(row, "step_time_sec") for row in valid_rows)
    total_samples = sum(_to_float(row, "batch_size") for row in valid_rows)

    avg_data_time_sec = _avg_csv(valid_rows, "data_time_sec")
    avg_compute_time_sec = _avg_csv(valid_rows, "compute_time_sec")

    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "total_time_sec": total_time_sec,
        **build_data_bottleneck_metrics(
            avg_data_time_sec=avg_data_time_sec,
            avg_compute_time_sec=avg_compute_time_sec,
        ),
        "batches_per_sec": len(valid_rows) / max(total_time_sec, 1e-12),
        "samples_per_sec": total_samples / max(total_time_sec, 1e-12),
        "avg_data_time_sec": avg_data_time_sec,
        "avg_compute_time_sec": avg_compute_time_sec,
        "avg_step_time_sec": _avg_csv(valid_rows, "step_time_sec"),
        "avg_h2d_time_sec": _avg_csv(valid_rows, "h2d_time_sec"),
        "avg_forward_time_sec": _avg_csv(valid_rows, "forward_time_sec"),
        "avg_backward_time_sec": _avg_csv(valid_rows, "backward_time_sec"),
        "avg_optimizer_step_time_sec": _avg_csv(
            valid_rows,
            "optimizer_step_time_sec",
        ),
        "avg_baseline_io_time_sec": _avg_csv(valid_rows, "baseline_io_time_sec"),
        "avg_baseline_decode_time_sec": _avg_csv(valid_rows, "baseline_decode_time_sec"),
        "avg_baseline_transform_time_sec": _avg_csv(
            valid_rows,
            "baseline_transform_time_sec",
        ),
        "avg_batchflow_worker_io_time_sec": _avg_csv(
            valid_rows,
            "batchflow_worker_io_time_sec",
        ),
        "avg_batchflow_worker_decode_time_sec": _avg_csv(
            valid_rows,
            "batchflow_worker_decode_time_sec",
        ),
        "avg_batchflow_worker_transform_time_sec": _avg_csv(
            valid_rows,
            "batchflow_worker_transform_time_sec",
        ),
        "avg_batchflow_worker_stack_time_sec": _avg_csv(
            valid_rows,
            "batchflow_worker_stack_time_sec",
        ),
        "avg_batchflow_worker_serialize_time_sec": _avg_csv(
            valid_rows,
            "batchflow_worker_serialize_time_sec",
        ),
        "avg_batchflow_fetch_time_sec": _avg_csv(valid_rows, "batchflow_fetch_time_sec"),
        "avg_batchflow_coordinator_rpc_time_sec": _avg_csv(
            valid_rows,
            "batchflow_coordinator_rpc_time_sec",
        ),
        "avg_batchflow_coordinator_sleep_time_sec": _avg_csv(
            valid_rows,
            "batchflow_coordinator_sleep_time_sec",
        ),
        "avg_batchflow_coordinator_wait_total_time_sec": _avg_csv(
            valid_rows,
            "batchflow_coordinator_wait_total_time_sec",
        ),
        "avg_batchflow_coordinator_pending_polls": _avg_csv(
            valid_rows,
            "batchflow_coordinator_pending_polls",
        ),
        "avg_trainer_decode_time_sec": _avg_csv(
            valid_rows,
            "trainer_decode_time_sec",
        ),
        "avg_trainer_pin_time_sec": _avg_csv(valid_rows, "trainer_pin_time_sec"),
        "avg_prefetch_queue_size_before_put": _avg_csv(
            valid_rows,
            "prefetch_queue_size_before_put",
        ),
        "avg_trainer_queue_size_after_get": _avg_csv(
            valid_rows,
            "trainer_queue_size_after_get",
        ),
        "avg_trainer_queue_empty_events": _avg_csv(
            valid_rows,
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

        self.workload_dir = self.results_dir / self.workload_name
        self.workload_dir.mkdir(parents=True, exist_ok=True)

        self.all_single_job_summaries_path = (
            self.results_dir / "all_single_job_summaries.csv"
        )
        self.all_multi_job_aggregate_summaries_path = (
            self.results_dir / "all_multi_job_aggregate_summaries.csv"
        )

    def save_resolved_config(self) -> None:
        config_path = self.workload_dir / "exp_config.yaml"
        OmegaConf.save(config=self.cfg, f=str(config_path), resolve=True)

    def _base_meta(self, *, num_jobs: int) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "workload_name": self.workload_name,
            "run_id": self.run_id,
            "run_timestamp": self.run_timestamp,
            "num_jobs": num_jobs,
        }

    def steps_path_for_job(
        self,
        *,
        job_name: str,
        num_jobs: int,
    ) -> Path:
        if num_jobs == 1:
            return self.workload_dir / "steps.csv"

        return self.workload_dir / f"steps_{_sanitize_filename(job_name)}.csv"

    def make_step_writer(
        self,
        *,
        job_name: str,
        num_jobs: int,
        flush_every_steps: int = 10,
    ) -> CsvStepWriter:
        return CsvStepWriter(
            path=self.steps_path_for_job(job_name=job_name, num_jobs=num_jobs),
            base_meta=self._base_meta(num_jobs=num_jobs),
            job_name=job_name,
            flush_every_steps=flush_every_steps,
        )

    def write_single_job_summary_from_steps(
        self,
        *,
        job_name: str,
        mode: str,
        warmup_steps: int,
        extra_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        path = self.steps_path_for_job(job_name=job_name, num_jobs=1)

        summary = build_summary_from_steps_csv(
            path=path,
            mode=mode,
            warmup_steps=warmup_steps,
            extra_summary=extra_summary,
        )

        summary.update(self._base_meta(num_jobs=1))
        summary["job_name"] = job_name

        write_rows_csv(
            self.workload_dir / "summary.csv",
            [summary],
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        append_row_csv(
            self.all_single_job_summaries_path,
            summary,
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        return summary

    def write_multi_job_summary_from_steps(
        self,
        *,
        jobs: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        num_jobs = len(jobs)
        meta = self._base_meta(num_jobs=num_jobs)

        summary_rows: list[dict[str, Any]] = []

        for job in jobs:
            job_name = str(job["job_name"])
            mode = str(job["mode"])
            warmup_steps = int(job["warmup_steps"])
            extra_summary = job.get("extra_summary") or {}

            path = self.steps_path_for_job(job_name=job_name, num_jobs=num_jobs)

            summary = build_summary_from_steps_csv(
                path=path,
                mode=mode,
                warmup_steps=warmup_steps,
                extra_summary=extra_summary,
            )

            summary.update(meta)
            summary["job_name"] = job_name
            summary_rows.append(summary)

        write_rows_csv(
            self.workload_dir / "summary.csv",
            summary_rows,
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        aggregate_summary = self._build_aggregate_summary(summary_rows)
        aggregate_summary.update(meta)

        write_rows_csv(
            self.workload_dir / "aggregate_summary.csv",
            [aggregate_summary],
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        append_row_csv(
            self.all_multi_job_aggregate_summaries_path,
            aggregate_summary,
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        return summary_rows, aggregate_summary

    def _build_aggregate_summary(
        self,
        summary_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        total_samples_per_sec = sum(
            float(row.get("samples_per_sec", 0.0) or 0.0)
            for row in summary_rows
        )
        total_batches_per_sec = sum(
            float(row.get("batches_per_sec", 0.0) or 0.0)
            for row in summary_rows
        )

        num_jobs = max(len(summary_rows), 1)

        return {
            "aggregate_samples_per_sec": total_samples_per_sec,
            "aggregate_batches_per_sec": total_batches_per_sec,
            "mean_samples_per_sec_per_job": total_samples_per_sec / num_jobs,
            "mean_batches_per_sec_per_job": total_batches_per_sec / num_jobs,
            "steps_completed": min(
                int(float(row.get("steps_completed", 0) or 0))
                for row in summary_rows
            )
            if summary_rows
            else 0,
        }