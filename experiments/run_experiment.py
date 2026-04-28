from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.common.reporting import ExperimentReporter
from experiments.config.types import (
    BatchflowClientConfig,
    JobConfig,
    PytorchSystemConfig,
)
from experiments.runners.batchflow_runner import run_batchflow_jobs
from experiments.runners.pytorch_runner import run_pytorch_jobs


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

LOGGER = logging.getLogger("experiments.run_experiment")


def _to_plain_dict(cfg: DictConfig | dict[str, Any] | None) -> dict[str, Any]:
    if cfg is None:
        return {}

    if isinstance(cfg, DictConfig):
        return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]

    return dict(cfg)


def _build_batchflow_client_config(cfg: DictConfig) -> BatchflowClientConfig:
    system_client = _to_plain_dict(cfg.system.get("client"))
    workload_client = _to_plain_dict(cfg.workload.get("batchflow_client"))

    return BatchflowClientConfig(
        **{
            **system_client,
            **workload_client,
        }
    )


def _build_pytorch_config(cfg: DictConfig) -> PytorchSystemConfig:
    workload_pytorch = _to_plain_dict(cfg.workload.get("pytorch"))

    return PytorchSystemConfig(
        name="pytorch",
        **workload_pytorch,
    )


def _build_job(cfg: dict[str, Any]) -> JobConfig:
    return JobConfig(
        name=str(cfg["name"]),
        dataset_name=str(cfg["dataset_name"]),
        dataset_version=str(cfg["dataset_version"]),
        dataset_uri=str(cfg["dataset_uri"]),
        split=str(cfg["split"]),
        region_name=cfg.get("region_name"),
        model_name=str(cfg["model_name"]),
        transform_name=str(cfg["transform_name"]),
        batch_size=int(cfg["batch_size"]),
        num_steps=int(cfg["num_steps"]),
        warmup_steps=int(cfg["warmup_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        seed=int(cfg["seed"]),
        shuffle=bool(cfg.get("shuffle", True)),
        drop_last=bool(cfg.get("drop_last", False)),
        device=str(cfg.get("device", "auto")),
        use_amp=cfg.get("use_amp"),
        simulated_processing_delay_ms=float(
            cfg.get("simulated_processing_delay_ms", 0.0) or 0.0
        ),
        simulated_compute_time_s=float(
            cfg.get("simulated_compute_time_s", 0.0) or 0.0
        ),
    )


def _build_jobs(cfg: DictConfig) -> tuple[JobConfig, ...]:
    job_defaults = _to_plain_dict(cfg.workload.get("job_defaults"))

    jobs = tuple(
        _build_job(
            {
                **job_defaults,
                **_to_plain_dict(job_cfg),
            }
        )
        for job_cfg in cfg.workload.jobs
    )

    if not jobs:
        raise ValueError("workload must contain at least one job")

    return jobs


def _write_results(
    *,
    reporter: ExperimentReporter,
    result,
) -> None:
    if len(result.per_job_results) == 1:
        job_name, job_result = next(iter(result.per_job_results.items()))

        reporter.write_single_job_run(
            job_name=job_name,
            step_rows=job_result.step_rows,
            summary_row=job_result.summary_row,
        )
        return

    per_job_payload: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    aggregate_samples_per_sec = 0.0
    aggregate_batches_per_sec = 0.0

    for job_name, job_result in result.per_job_results.items():
        per_job_payload[job_name] = (
            job_result.step_rows,
            job_result.summary_row,
        )

        aggregate_samples_per_sec += float(
            job_result.summary_row.get("samples_per_sec", 0.0) or 0.0
        )
        aggregate_batches_per_sec += float(
            job_result.summary_row.get("batches_per_sec", 0.0) or 0.0
        )

    aggregate_summary = {
        "aggregate_samples_per_sec": aggregate_samples_per_sec,
        "aggregate_batches_per_sec": aggregate_batches_per_sec,
        "mean_samples_per_sec_per_job": aggregate_samples_per_sec
        / max(1, len(per_job_payload)),
        "mean_batches_per_sec_per_job": aggregate_batches_per_sec
        / max(1, len(per_job_payload)),
    }

    reporter.write_multi_job_run(
        per_job_results=per_job_payload,
        aggregate_summary=aggregate_summary,
    )


@hydra.main(config_path="./config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    mp.freeze_support()

    jobs = _build_jobs(cfg)
    system_name = str(cfg.system.name)

    workload_name = str(cfg.workload.name)
    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    reporter = ExperimentReporter(
        results_dir=Path(cfg.workload.results_dir),
        workload_name=workload_name,
        system_name=system_name,
        cfg=cfg,
        run_id=run_id,
        run_timestamp=run_timestamp,
    )
    reporter.save_resolved_config()

    LOGGER.info(
        "starting workload=%s system=%s num_jobs=%s",
        workload_name,
        system_name,
        len(jobs),
    )

    if system_name == "pytorch":
        result = run_pytorch_jobs(
            job_configs=jobs,
            pytorch_config=_build_pytorch_config(cfg),
            run_name=workload_name,
        )

    elif system_name == "batchflow":
        result = run_batchflow_jobs(
            job_configs=jobs,
            batchflow_client_config=_build_batchflow_client_config(cfg),
            run_name=workload_name,
        )

    else:
        raise ValueError(f"unsupported system.name={system_name!r}")

    _write_results(
        reporter=reporter,
        result=result,
    )

    LOGGER.info(
        "all experiments complete. results in %s",
        reporter.workload_dir.resolve(),
    )


if __name__ == "__main__":
    main()