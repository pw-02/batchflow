from __future__ import annotations

import logging
import time
from dataclasses import replace

from experiments.multi_job.multi_job_configs import experiment_registry
from experiments.multi_job.compare_multi_job import _run_bundle
from experiments.common.io import ExperimentCsvWriters


LOGGER = logging.getLogger("batchflow.experiments.smoke_test_scheduler")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    # Use one very small simulated bundle for fast smoke testing.
    bundle = registry["two_job_fast_slow_simulated"]

    # Make it very short / cheap.
    smoke_cfg = replace(
        bundle.config,
        num_steps=6,
        warmup_steps=1,
        total_batchflow_workers=2,
    )

    out_dir = smoke_cfg.results_dir / "smoke_test_scheduler"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    for mode in ("fifo_static", "coordinator_adaptive", "trainer_feedback"):
        LOGGER.info("running smoke test for scheduler_mode=%s", mode)

        smoke_bundle = replace(
            bundle,
            name=f"{bundle.name}_{mode}_smoke",
            config=replace(smoke_cfg, scheduler_mode=mode),
        )

        _run_bundle(
            bundle=smoke_bundle,
            writers=writers,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )

    writers.close()
    LOGGER.info("smoke test complete. results in %s", out_dir)


if __name__ == "__main__":
    main()