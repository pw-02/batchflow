from __future__ import annotations

import logging
import time
from pathlib import Path

from batchflow.experiments.common.io import ExperimentCsvWriters
from batchflow.experiments.common.single_job_runner import (
    build_single_job_batchflow_runtime,
    run_batchflow_single_job,
    run_pytorch_single_job,
)
from batchflow.experiments.single_job.single_job_configs import (
    SingleJobExperimentBundle,
    SingleJobRunSpec,
    experiment_registry,
)

LOGGER = logging.getLogger("batchflow.experiments.compare_single_job")


def _run_bundle(
    *,
    bundle: SingleJobExperimentBundle,
    writers: ExperimentCsvWriters,
    run_id: str,
    run_timestamp: str,
) -> None:
    config = bundle.config

    LOGGER.info(
        "starting single-job experiment=%s",
        bundle.name,
    )

    for run_spec in bundle.run_specs:
        result = None

        if run_spec.job_spec.system == "pytorch":
            if "pytorch" not in config.selected_systems:
                continue

            result = run_pytorch_single_job(
                config=config,
                job_spec=run_spec.job_spec,
                pytorch_num_workers=run_spec.pytorch_num_workers,
                pytorch_persistent_workers=run_spec.pytorch_persistent_workers,
            )

        elif run_spec.job_spec.system == "batchflow":
            if "batchflow" not in config.selected_systems:
                continue

            runtime, num_classes = build_single_job_batchflow_runtime(
                config,
                worker_count=run_spec.batchflow_worker_count,
            )
            try:
                result = run_batchflow_single_job(
                    config=config,
                    job_spec=run_spec.job_spec,
                    worker_count=run_spec.batchflow_worker_count,
                    num_classes=num_classes,
                )
            finally:
                runtime.shutdown()

        else:
            raise ValueError(f"unsupported single-job system={run_spec.job_spec.system}")

        assert result is not None

        for row in result.step_rows:
            row["run_id"] = run_id
            row["run_timestamp"] = run_timestamp
            row["experiment_name"] = bundle.name
            row["experiment_config_name"] = bundle.name
            row["selected_systems"] = ",".join(config.selected_systems)

        summary = dict(result.summary_row)
        summary["run_id"] = run_id
        summary["run_timestamp"] = run_timestamp
        summary["experiment_name"] = bundle.name
        summary["experiment_config_name"] = bundle.name
        summary["selected_systems"] = ",".join(config.selected_systems)

        writers.log_step_rows(result.step_rows)
        writers.log_summary_row(summary)

        LOGGER.info(
            "finished run: experiment=%s run=%s",
            bundle.name,
            run_spec.run_name,
        )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    selected_experiments = [
        "single_job_baselines",
    ]

    out_dir = Path("results") / "compare_single_job"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    for experiment_name in selected_experiments:
        bundle = registry[experiment_name]
        _run_bundle(
            bundle=bundle,
            writers=writers,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )

    writers.close()
    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()