from __future__ import annotations

import json
import logging
import multiprocessing as mp
import time
from pathlib import Path

from experiments.common.io import ExperimentCsvWriters
from backup.multi_job.configs import (
    batchflow_multi_job_fast_slow_pair,
    pytorch_multi_job_fast_slow_pair,
    pytorch_multi_job_four_gpu_example,
)
from backup.batchflow_multi_job_runner import run_batchflow_multi_job
from backup.pytorch_multi_job_runner import run_pytorch_multi_job

LOGGER = logging.getLogger("experiments.multi_job.benchmark_multi_job")


def main() -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    run_specs = [
        *pytorch_multi_job_fast_slow_pair(),
        *batchflow_multi_job_fast_slow_pair(
            worker_launch_mode="thread",
            scheduler_mode="fifo_static",
        ),
        *batchflow_multi_job_fast_slow_pair(
            worker_launch_mode="thread",
            scheduler_mode="planner_adaptive",
        ),
        *batchflow_multi_job_fast_slow_pair(
            worker_launch_mode="thread",
            scheduler_mode="trainer_feedback",
        ),

        # *pytorch_multi_job_four_gpu_example(),
    ]

    out_dir = Path("results") / "benchmark_multi_job"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    try:
        for spec in run_specs:
            LOGGER.info(
                "starting multi-job run=%s system=%s",
                spec.run_name,
                spec.system_name,
            )

            if spec.system_name == "pytorch":
                result = run_pytorch_multi_job(
                    job_specs=spec.job_specs,
                    execution=spec.execution,
                    system=spec.system,
                    run_name=spec.run_name,
                )
                runner_name = "pytorch"
                system_config = getattr(spec.system, "to_dict", spec.system)
                execution_config = getattr(spec.execution, "to_dict", spec.execution)

            elif spec.system_name == "batchflow":
                result = run_batchflow_multi_job(
                    job_specs=spec.job_specs,
                    execution_config=spec.execution,
                    batchflow_config=spec.system,
                    run_name=spec.run_name,
                    mode="process",  # change to "thread" for debugging only
                )
                runner_name = "batchflow"
                system_config = getattr(spec.system, "to_dict", spec.system)
                execution_config = getattr(spec.execution, "to_dict", spec.execution)

            else:
                raise ValueError(f"unsupported multi-job system_name={spec.system_name}")

            aggregate_samples_per_sec = 0.0
            aggregate_batches_per_sec = 0.0
            num_jobs = len(result.per_job_results)

            for job_name, job_result in result.per_job_results.items():
                for row in job_result.step_rows:
                    row["run_id"] = run_id
                    row["run_timestamp"] = run_timestamp
                    row["experiment_name"] = "benchmark_multi_job"
                    row["experiment_config_name"] = "benchmark_multi_job"
                    row["parent_run_name"] = spec.run_name
                    row["runner"] = runner_name

                summary = dict(job_result.summary_row)
                summary["run_id"] = run_id
                summary["run_timestamp"] = run_timestamp
                summary["experiment_name"] = "benchmark_multi_job"
                summary["experiment_config_name"] = "benchmark_multi_job"
                summary["parent_run_name"] = spec.run_name
                summary["runner"] = runner_name
                summary["system_config"] = json.dumps(system_config, sort_keys=True)
                summary["execution_config"] = json.dumps(execution_config, sort_keys=True)

                writers.log_step_rows(job_result.step_rows)
                writers.log_summary_row(summary)
                writers.flush()

                aggregate_samples_per_sec += float(summary.get("samples_per_sec", 0.0) or 0.0)
                aggregate_batches_per_sec += float(summary.get("batches_per_sec", 0.0) or 0.0)

                LOGGER.info(
                    "finished job=%s samples_per_sec=%s assigned_device=%s",
                    job_name,
                    summary.get("samples_per_sec"),
                    summary.get("assigned_device"),
                )

            aggregate_summary = {
                "run_id": run_id,
                "run_timestamp": run_timestamp,
                "experiment_name": "benchmark_multi_job",
                "experiment_config_name": "benchmark_multi_job",
                "run_name": spec.run_name,
                "runner": runner_name,
                "num_jobs": num_jobs,
                "aggregate_samples_per_sec": aggregate_samples_per_sec,
                "aggregate_batches_per_sec": aggregate_batches_per_sec,
                "mean_samples_per_sec_per_job": (
                    aggregate_samples_per_sec / max(1, num_jobs)
                ),
                "mean_batches_per_sec_per_job": (
                    aggregate_batches_per_sec / max(1, num_jobs)
                ),
                "system_config": json.dumps(system_config, sort_keys=True),
                "execution_config": json.dumps(execution_config, sort_keys=True),
            }

            writers.log_aggregate_summary_row(aggregate_summary)
            writers.flush()

            LOGGER.info(
                "finished multi-job run=%s aggregate_samples_per_sec=%s num_jobs=%s",
                spec.run_name,
                aggregate_samples_per_sec,
                num_jobs,
            )
    finally:
        writers.close()

    LOGGER.info("all multi-job experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()