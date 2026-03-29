from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path

from experiments.common.io import ExperimentCsvWriters
from experiments.runners.batchflow_runner import (
    launch_batchflow_runtime,
    run_batchflow_single_job,
)
from experiments.runners.pytorch_runner import run_pytorch_single_job
from experiments.single_job.configs import (
    batchflow_single_job_single_machine_worker_sweep,
    pytorch_single_job_single_machine_worker_sweep,
    resnet18_batchflow_v_pyorch_single_job_single_machine,
)

LOGGER = logging.getLogger("experiments.single_job.benchmark_single_job")


def main() -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    run_specs = [
        # *pytorch_single_job_single_machine_worker_sweep(),
        # *batchflow_single_job_single_machine_worker_sweep(),
        * resnet18_batchflow_v_pyorch_single_job_single_machine(),
        # *batchflow_single_job_single_machine_worker_sweep(worker_launch_mode="process"),
    ]

    out_dir = Path("results") / "benchmark_single_job"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    for spec in run_specs:
        LOGGER.info("starting run=%s system=%s", spec.run_name, spec.system_name)

        if spec.system_name == "pytorch":
            result = run_pytorch_single_job(
                workload=spec.workload,
                execution=spec.execution,
                system=spec.system,
                run_name=spec.run_name,
            )

        elif spec.system_name == "batchflow":
            runtime, num_classes = launch_batchflow_runtime(
                workload=spec.workload,
                execution=spec.execution,
                system=spec.system,
            )
            try:
                result = run_batchflow_single_job(
                    workload=spec.workload,
                    execution=spec.execution,
                    system=spec.system,
                    run_name=spec.run_name,
                    num_classes=num_classes,
                )
            finally:
                runtime.shutdown()

        else:
            raise ValueError(f"unsupported system_name={spec.system_name}")

        for row in result.step_rows:
            row["run_id"] = run_id
            row["run_timestamp"] = run_timestamp
            row["experiment_name"] = "benchmark_single_job"
            row["experiment_config_name"] = "benchmark_single_job"

        summary = dict(result.summary_row)
        summary["run_id"] = run_id
        summary["run_timestamp"] = run_timestamp
        summary["experiment_name"] = "benchmark_single_job"
        summary["experiment_config_name"] = "benchmark_single_job"
        


        writers.log_step_rows(result.step_rows)
        writers.log_summary_row(summary)
        writers.flush()

        LOGGER.info(
            "finished run=%s samples_per_sec=%s",
            spec.run_name,
            summary.get("samples_per_sec"),
        )

    writers.close()
    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()