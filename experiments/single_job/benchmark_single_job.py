from __future__ import annotations

import json
import logging
import multiprocessing as mp
import time
from dataclasses import replace
from pathlib import Path

from experiments.common.io import ExperimentCsvWriters
from experiments.runners.batchflow_runner import run_batchflow_experiment
from experiments.runners.pytorch_runner import run_pytorch_experiment
from experiments.single_job.configs import (
    batchflow_config_sweep_resnet18,
    # batchflow_single_job_single_machine,
    # pytorch_single_job_single_machine,
    resnet18_batchflow_v_pytorch_single_job_single_machine,
    batchflow_single_job_single_machine_worker_sweep,
    pytorch_single_job_single_machine_worker_sweep,

    # resnet18_batchflow_v_pytorch_single_job_single_machine,
)

LOGGER = logging.getLogger("experiments.single_job.benchmark_single_job")


def main() -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    run_specs = [
        *pytorch_single_job_single_machine_worker_sweep(),
        # *batchflow_config_sweep_resnet18(),
        #  *batchflow_single_job_single_machine(),
        #  *pytorch_single_job_single_machine(),
        # *batchflow_single_job_single_machine_worker_sweep(),
        # *resnet18_batchflow_v_pytorch_single_job_single_machine(),
        # *batchflow_single_job_single_machine_worker_sweep(worker_launch_mode="process"),
    ]

    if not run_specs:
        raise ValueError("no run specs configured")

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    experiment_name = run_specs[0].experiment_name
    out_dir = run_specs[0].results_root / experiment_name
    
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    try:
        for spec in run_specs:
           
            LOGGER.info(
                "starting run=%s system=%s results_dir=%s",
                spec.run_name,
                spec.system_name,
                spec.execution.results_dir,
            )

            if spec.system_name == "pytorch":
                result = run_pytorch_experiment(
                    workload=spec.workload,
                    execution=spec.execution,
                    system=spec.system,
                    run_name=spec.run_name,
                )

            elif spec.system_name == "batchflow":
                result = run_batchflow_experiment(
                    workload_config=spec.workload,
                    execution_config=spec.execution,
                    batchflow_config=spec.system,
                    run_name=spec.run_name,
                )

            else:
                raise ValueError(f"unsupported system_name={spec.system_name}")

            metrics = result["metrics"]
            step_rows = metrics["step_rows"]
            summary_row = dict(metrics["summary_row"])

            for row in step_rows:
                row["run_id"] = run_id
                row["run_timestamp"] = run_timestamp
                row["experiment_name"] = spec.experiment_name
                row["experiment_config_name"] = spec.experiment_config_name
                row["run_name"] = spec.run_name
                row["runner"] = result["runner"]
                row["results_dir"] = str(spec.execution.results_dir)

            summary_row.update(
                {
                    "run_id": run_id,
                    "run_timestamp": run_timestamp,
                    "experiment_name": spec.experiment_name,
                    "experiment_config_name": spec.experiment_config_name,
                    "run_name": spec.run_name,
                    "runner": result["runner"],
                    "results_dir": str(spec.execution.results_dir),
                    "system_config": json.dumps(result["system"], sort_keys=True),
                    "workload_config": json.dumps(result["workload"], sort_keys=True),
                    "execution_config": json.dumps(result["execution"], sort_keys=True),
                }
            )

            writers.log_step_rows(step_rows)
            writers.log_summary_row(summary_row)
            writers.flush()

            LOGGER.info(
                "finished run=%s samples_per_sec=%s",
                spec.run_name,
                summary_row.get("samples_per_sec"),
            )
    finally:
        writers.close()

    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()