from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path

from experiments.common.io import ExperimentCsvWriters
from experiments.multi_job.configs import (
    batchflow_multi_job_fast_slow_pair,
    batchflow_multi_job_mixed_models_sweep,
    pytorch_multi_job_fast_slow_pair,
    pytorch_multi_job_mixed_models_sweep,
)
from experiments.runners.batchflow_multi_job_runner import run_batchflow_multi_job
from experiments.runners.pytorch_multi_job_runner import run_pytorch_multi_job

LOGGER = logging.getLogger("experiments.multi_job.benchmark_multi_job")


def main() -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    run_specs = [
        *pytorch_multi_job_fast_slow_pair(),
        *batchflow_multi_job_fast_slow_pair(worker_launch_mode="thread", scheduler_mode="fifo_static"),
        *batchflow_multi_job_fast_slow_pair(worker_launch_mode="thread", scheduler_mode="planner_adaptive"),
        *batchflow_multi_job_fast_slow_pair(worker_launch_mode="thread", scheduler_mode="trainer_feedback"),

        # Optional larger sweep:
        # *pytorch_multi_job_mixed_models_sweep(),
        # *batchflow_multi_job_mixed_models_sweep(worker_launch_mode="thread"),
        # *batchflow_multi_job_mixed_models_sweep(worker_launch_mode="process"),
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

    for spec in run_specs:
        LOGGER.info("starting multi-job run=%s system=%s", spec.run_name, spec.system_name)

        if spec.system_name == "pytorch":
            result = run_pytorch_multi_job(
                workloads=spec.workloads,
                execution=spec.execution,
                system=spec.system,
                run_name=spec.run_name,
            )
        elif spec.system_name == "batchflow":
            result = run_batchflow_multi_job(
                workloads=spec.workloads,
                execution=spec.execution,
                system=spec.system,
                run_name=spec.run_name,
            )
        else:
            raise ValueError(f"unsupported multi-job system_name={spec.system_name}")

        for job_name, job_result in result.per_job_results.items():
            for row in job_result.step_rows:
                row["run_id"] = run_id
                row["run_timestamp"] = run_timestamp
                row["experiment_name"] = "benchmark_multi_job"
                row["experiment_config_name"] = "benchmark_multi_job"

            summary = dict(job_result.summary_row)
            summary["run_id"] = run_id
            summary["run_timestamp"] = run_timestamp
            summary["experiment_name"] = "benchmark_multi_job"
            summary["experiment_config_name"] = "benchmark_multi_job"

            writers.log_step_rows(job_result.step_rows)
            writers.log_summary_row(summary)
            writers.flush()

            LOGGER.info(
                "finished job=%s samples_per_sec=%s",
                job_name,
                summary.get("samples_per_sec"),
            )

    writers.close()
    LOGGER.info("all multi-job experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()