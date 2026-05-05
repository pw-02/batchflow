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
    BatchFlowJobDatasetConfig,
    BatchFlowTorchClientConfig,
    JobConfig,
    PytorchJobDatasetConfig,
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


def _build_batchflow_torch_client_config(
    cfg: DictConfig,
) -> BatchFlowTorchClientConfig:
    system_client = _to_plain_dict(cfg.system.get("client"))
    workload_client = _to_plain_dict(cfg.workload.get("batchflow_client"))

    return BatchFlowTorchClientConfig(
        **{
            **system_client,
            **workload_client,
        }
    )


def _build_pytorch_config(cfg: DictConfig) -> PytorchSystemConfig:
    system_values = _to_plain_dict(cfg.system)
    workload_values = _to_plain_dict(cfg.workload.get("pytorch"))

    merged = {
        **system_values,
        **workload_values,
    }

    return PytorchSystemConfig(
        name="pytorch",
        num_workers=int(merged.get("num_workers", 0)),
        persistent_workers=bool(merged.get("persistent_workers", False)),
    )


def _build_batchflow_dataset_config(
    cfg: dict[str, Any],
) -> BatchFlowJobDatasetConfig:
    batchflow_cfg = dict(cfg.get("batchflow", {}))

    return BatchFlowJobDatasetConfig(
        dataset_id=str(batchflow_cfg["dataset_id"]),
    )


def _build_pytorch_dataset_config(
    cfg: dict[str, Any],
) -> PytorchJobDatasetConfig:
    pytorch_cfg = dict(cfg.get("pytorch", {}))

    return PytorchJobDatasetConfig(
        dataset_name=str(pytorch_cfg["dataset_name"]),
        dataset_uri=str(pytorch_cfg["dataset_uri"]),
        split=str(pytorch_cfg.get("split", "train")),
        transform_name=str(pytorch_cfg["transform_name"]),
        batch_size=int(pytorch_cfg["batch_size"]),
        shuffle=bool(pytorch_cfg.get("shuffle", True)),
        drop_last=bool(pytorch_cfg.get("drop_last", False)),
    )


def _build_job(cfg: dict[str, Any]) -> JobConfig:
    return JobConfig(
        name=str(cfg["name"]),
        model_name=str(cfg["model_name"]),
        num_steps=int(cfg["num_steps"]),
        warmup_steps=int(cfg["warmup_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        seed=int(cfg["seed"]),
        batchflow=_build_batchflow_dataset_config(cfg),
        pytorch=_build_pytorch_dataset_config(cfg),
        device=str(cfg.get("device", "auto")),
        use_amp=cfg.get("use_amp"),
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


@hydra.main(config_path="./config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    mp.freeze_support()

    job_configs = _build_jobs(cfg)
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
        len(job_configs),
    )

    if system_name == "pytorch":
        run_pytorch_jobs(
            job_configs=job_configs,
            pytorch_config=_build_pytorch_config(cfg),
            output_dir=reporter.workload_dir,
        )

        reporter.write_summaries_from_step_files(
            jobs=job_configs,
            mode="pytorch",
        )

    elif system_name == "batchflow":
        run_batchflow_jobs(
            job_configs=job_configs,
            batchflow_client_config=_build_batchflow_torch_client_config(cfg),
            output_dir=reporter.workload_dir,
        )

        reporter.write_summaries_from_step_files(
            jobs=job_configs,
            mode="batchflow",
        )

    else:
        raise ValueError(f"unsupported system.name={system_name!r}")

    LOGGER.info(
        "all experiments complete. results in %s",
        reporter.workload_dir.resolve(),
    )


if __name__ == "__main__":
    main()