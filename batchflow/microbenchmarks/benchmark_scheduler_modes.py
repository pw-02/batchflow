from __future__ import annotations

import logging
import time
from dataclasses import replace

from experiments.common.io import ExperimentCsvWriters
from experiments.multi_job.compare_multi_job import _run_bundle
from experiments.multi_job.multi_job_configs import experiment_registry


LOGGER = logging.getLogger("batchflow.experiments.benchmark_scheduler_modes")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    # Pick the bundles you want to benchmark.
    selected_experiments = [
        "two_job_fast_slow_simulated",
        "three_job_mixed_simulated",
        # "two_job_real_models",
    ]

    scheduler_modes = [
        "fifo_static",
        "coordinator_adaptive",
        "trainer_feedback",
    ]

    repeats = 3

    out_dir = registry[selected_experiments[0]].config.results_dir / "benchmark_scheduler_modes"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting scheduler benchmark run_id=%s", run_id)

    for experiment_name in selected_experiments:
        base_bundle = registry[experiment_name]

        for scheduler_mode in scheduler_modes:
            for repeat_idx in range(repeats):
                LOGGER.info(
                    "benchmarking experiment=%s scheduler_mode=%s repeat=%s/%s",
                    experiment_name,
                    scheduler_mode,
                    repeat_idx + 1,
                    repeats,
                )

                bench_bundle = replace(
                    base_bundle,
                    name=f"{experiment_name}_{scheduler_mode}_rep{repeat_idx}",
                    config=replace(
                        base_bundle.config,
                        scheduler_mode=scheduler_mode,
                    ),
                )

                _run_bundle(
                    bundle=bench_bundle,
                    writers=writers,
                    run_id=run_id,
                    run_timestamp=run_timestamp,
                )

    writers.close()
    LOGGER.info("benchmark complete. results in %s", out_dir)


if __name__ == "__main__":
    main()