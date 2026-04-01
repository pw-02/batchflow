from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


SUMMARY_PREFERRED_COLUMN_ORDER = [
    # identifiers
    "system_name",
    "workload_name",
    "job_name",
    "run_id",
    "run_timestamp",
    "num_jobs",
    # common performance metrics
    "steps_completed",
    "total_time_sec",
    "samples_per_sec",
    "batches_per_sec",
    "avg_step_time_sec",
    "avg_data_time_sec",
    "avg_compute_time_sec",
    "data_to_compute_ratio",
    "data_bottleneck_percent",
    # aggregate metrics
    "aggregate_samples_per_sec",
    "aggregate_batches_per_sec",
    "mean_samples_per_sec_per_job",
    "mean_batches_per_sec_per_job",
]

STEP_PREFERRED_COLUMN_ORDER = [
    # identifiers
    "system_name",
    "workload_name",
    "job_name",
    "run_id",
    "run_timestamp",
    "num_jobs",
    # step indexing / progress
    "step",
    "global_step",
    "warmup",
    # common timings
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

        self.all_single_job_summaries_path = self.results_dir / "all_single_job_summaries.csv"
        self.all_multi_job_aggregate_summaries_path = (
            self.results_dir / "all_multi_job_aggregate_summaries.csv"
        )

    def save_resolved_config(self) -> None:
        config_path = self.workload_dir / "resolved_config.yaml"
        OmegaConf.save(config=self.cfg, f=str(config_path), resolve=True)

    def _base_meta(self, *, num_jobs: int) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "workload_name": self.workload_name,
            "run_id": self.run_id,
            "run_timestamp": self.run_timestamp,
            "num_jobs": num_jobs,
        }

    def write_single_job_run(
        self,
        *,
        job_name: str,
        step_rows: list[dict[str, Any]],
        summary_row: dict[str, Any],
    ) -> None:
        meta = self._base_meta(num_jobs=1)

        enriched_steps = []
        for row in step_rows:
            out = dict(row)
            out.update(meta)
            out["job_name"] = job_name
            enriched_steps.append(out)

        enriched_summary = dict(summary_row)
        enriched_summary.update(meta)
        enriched_summary["job_name"] = job_name

        write_rows_csv(
            self.workload_dir / "steps.csv",
            enriched_steps,
            preferred_order=STEP_PREFERRED_COLUMN_ORDER,
        )
        write_rows_csv(
            self.workload_dir / "summary.csv",
            [enriched_summary],
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )
        append_row_csv(
            self.all_single_job_summaries_path,
            enriched_summary,
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

    def write_multi_job_run(
        self,
        *,
        per_job_results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]],
        aggregate_summary: dict[str, Any],
    ) -> None:
        meta = self._base_meta(num_jobs=len(per_job_results))
        summary_rows: list[dict[str, Any]] = []

        for job_name, (step_rows, summary_row) in per_job_results.items():
            enriched_steps = []
            for row in step_rows:
                out = dict(row)
                out.update(meta)
                out["job_name"] = job_name
                enriched_steps.append(out)

            write_rows_csv(
                self.workload_dir / f"steps_{_sanitize_filename(job_name)}.csv",
                enriched_steps,
                preferred_order=STEP_PREFERRED_COLUMN_ORDER,
            )

            enriched_summary = dict(summary_row)
            enriched_summary.update(meta)
            enriched_summary["job_name"] = job_name
            summary_rows.append(enriched_summary)

        write_rows_csv(
            self.workload_dir / "summary.csv",
            summary_rows,
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )

        enriched_aggregate = dict(aggregate_summary)
        enriched_aggregate.update(meta)

        write_rows_csv(
            self.workload_dir / "aggregate_summary.csv",
            [enriched_aggregate],
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )
        append_row_csv(
            self.all_multi_job_aggregate_summaries_path,
            enriched_aggregate,
            preferred_order=SUMMARY_PREFERRED_COLUMN_ORDER,
        )