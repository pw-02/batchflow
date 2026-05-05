from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig

from batchflow.config.config_types import (
    CoordinatorConfig,
    DatasetConfig,
    DeploymentConfig,
    SchedulerConfig,
    WorkerConfig,
    WorkerHostConfig,
)
from batchflow.deployment.launch_batchflow import (
    launch_colocated_batchflow,
    setup_logging,
    stop_all,
)
from experiments.common.reporting import ExperimentReporter
from experiments.config.types import JobConfig
from experiments.run_experiment import (
    _build_batchflow_torch_client_config,
    _build_jobs,
)
from experiments.runners.batchflow_runner import run_batchflow_jobs


LOGGER = logging.getLogger("experiments.run_local_batchflow_experiment")


def _cfg_get(cfg: DictConfig, key: str, default: Any) -> Any:
    if cfg is None:
        return default

    value = cfg.get(key)

    if value is None:
        return default

    return value


def _get_local_batchflow_cfg(cfg: DictConfig) -> DictConfig | dict[str, Any]:
    return cfg.get("local_batchflow") or {}


def _validate_single_registered_dataset(job_configs: tuple[JobConfig, ...]) -> None:
    if not job_configs:
        raise ValueError("workload must contain at least one job")

    first = job_configs[0]

    expected_batchflow_dataset_id = first.batchflow.dataset_id
    expected_dataset_uri = first.pytorch.dataset_uri
    expected_split = first.pytorch.split
    expected_transform_name = first.pytorch.transform_name
    expected_batch_size = first.pytorch.batch_size
    expected_shuffle = first.pytorch.shuffle
    expected_drop_last = first.pytorch.drop_last

    for job in job_configs[1:]:
        if job.batchflow.dataset_id != expected_batchflow_dataset_id:
            raise ValueError(
                "local BatchFlow debug mode launches one registered dataset. "
                f"Expected batchflow.dataset_id={expected_batchflow_dataset_id!r}, "
                f"got {job.batchflow.dataset_id!r} for job={job.name!r}."
            )

        if job.pytorch.dataset_uri != expected_dataset_uri:
            raise ValueError(
                "local BatchFlow debug mode expects all jobs to use the same "
                f"dataset_uri. Expected {expected_dataset_uri!r}, "
                f"got {job.pytorch.dataset_uri!r} for job={job.name!r}."
            )

        if job.pytorch.split != expected_split:
            raise ValueError(
                "local BatchFlow debug mode expects all jobs to use the same split. "
                f"Expected {expected_split!r}, got {job.pytorch.split!r} "
                f"for job={job.name!r}."
            )

        if job.pytorch.transform_name != expected_transform_name:
            raise ValueError(
                "local BatchFlow debug mode expects all jobs to use the same "
                f"transform_name. Expected {expected_transform_name!r}, "
                f"got {job.pytorch.transform_name!r} for job={job.name!r}."
            )

        if job.pytorch.batch_size != expected_batch_size:
            raise ValueError(
                "local BatchFlow debug mode expects all jobs to use the same "
                f"batch_size. Expected {expected_batch_size}, "
                f"got {job.pytorch.batch_size} for job={job.name!r}."
            )

        if job.pytorch.shuffle != expected_shuffle:
            raise ValueError(
                "local BatchFlow debug mode expects all jobs to use the same "
                f"shuffle setting. Expected {expected_shuffle}, "
                f"got {job.pytorch.shuffle} for job={job.name!r}."
            )

        if job.pytorch.drop_last != expected_drop_last:
            raise ValueError(
                "local BatchFlow debug mode expects all jobs to use the same "
                f"drop_last setting. Expected {expected_drop_last}, "
                f"got {job.pytorch.drop_last} for job={job.name!r}."
            )


def make_local_deployment_config(
    *,
    cfg: DictConfig,
    num_jobs: int,
) -> DeploymentConfig:
    local_cfg = _get_local_batchflow_cfg(cfg)

    host = str(_cfg_get(local_cfg, "host", "127.0.0.1"))
    coordinator_port = int(_cfg_get(local_cfg, "coordinator_port", 50051))
    num_workers = int(_cfg_get(local_cfg, "num_workers", 1))
    worker_start_port = int(_cfg_get(local_cfg, "worker_start_port", 60061))

    lookahead_batches = int(
        _cfg_get(
            local_cfg,
            "lookahead_batches",
            _cfg_get(cfg.system.client, "lookahead_batches", 16),
        )
    )

    candidate_window_size = int(_cfg_get(local_cfg, "candidate_window_size", 32))
    reuse_threshold = float(_cfg_get(local_cfg, "reuse_threshold", 1.0))
    cache_cost_threshold = float(_cfg_get(local_cfg, "cache_cost_threshold", 8.0))
    target_ready_batches = int(
        _cfg_get(
            local_cfg,
            "target_ready_batches",
            _cfg_get(cfg.system.client, "max_ready_batches", 4),
        )
    )

    return DeploymentConfig(
        coordinator=CoordinatorConfig(
            host=host,
            port=coordinator_port,
            grpc_max_workers=max(8, num_jobs + num_workers + 2),
            default_lookahead=lookahead_batches,
            scheduler=SchedulerConfig(
                candidate_window_size=candidate_window_size,
                reuse_threshold=reuse_threshold,
                cache_cost_threshold=cache_cost_threshold,
                target_ready_batches=target_ready_batches,
            ),
        ),
        worker_hosts=[
            WorkerHostConfig(
                id="local",
                hostname=host,
                worker_count=num_workers,
                worker_port_start=worker_start_port,
                worker_config=WorkerConfig(),
            )
        ],
    )


def make_local_dataset_config(
    *,
    job_configs: tuple[JobConfig, ...],
    cfg: DictConfig,
) -> DatasetConfig:
    _validate_single_registered_dataset(job_configs)

    first = job_configs[0]
    local_cfg = _get_local_batchflow_cfg(cfg)

    dataset_id = str(_cfg_get(local_cfg, "dataset_id", first.batchflow.dataset_id))
    prefix_uri = str(_cfg_get(local_cfg, "prefix_uri", first.pytorch.dataset_uri))
    split = str(_cfg_get(local_cfg, "split", first.pytorch.split))
    transform_name = str(
        _cfg_get(local_cfg, "transform_name", first.pytorch.transform_name)
    )
    batch_size = int(_cfg_get(local_cfg, "batch_size", first.pytorch.batch_size))
    shuffle = bool(_cfg_get(local_cfg, "shuffle", first.pytorch.shuffle))
    drop_last = bool(_cfg_get(local_cfg, "drop_last", first.pytorch.drop_last))
    seed = int(_cfg_get(local_cfg, "seed", first.seed))

    return DatasetConfig(
        dataset_id=dataset_id,
        prefix_uri=prefix_uri,
        split=split,
        transform_name=transform_name,
        num_samples=0,
        batch_size=batch_size,
        drop_last=drop_last,
        shuffle=shuffle,
        seed=seed,
    )


@hydra.main(config_path="./config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    mp.freeze_support()

    job_configs = _build_jobs(cfg)
    workload_name = str(cfg.workload.name)
    system_name = "batchflow"

    run_id = f"local_run_{time.strftime('%Y%m%d_%H%M%S')}"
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

    runtime_dir = reporter.run_dir / "batchflow_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(
        base_dir=runtime_dir,
        level=str(_cfg_get(_get_local_batchflow_cfg(cfg), "log_level", "INFO")),
    )

    deployment_config = make_local_deployment_config(
        cfg=cfg,
        num_jobs=len(job_configs),
    )
    dataset_config = make_local_dataset_config(
        job_configs=job_configs,
        cfg=cfg,
    )

    LOGGER.info(
        "starting local BatchFlow service workload=%s dataset_id=%s source=%s",
        workload_name,
        dataset_config.dataset_id,
        dataset_config.prefix_uri,
    )
    LOGGER.info("coordinator_address=%s", deployment_config.coordinator.addr)
    LOGGER.info("run_dir=%s", reporter.run_dir.resolve())

    handles = []

    try:
        handles = launch_colocated_batchflow(
            deployment_config=deployment_config,
            dataset_config=dataset_config,
            run_dir=runtime_dir,
            log_level=str(_cfg_get(_get_local_batchflow_cfg(cfg), "log_level", "INFO")),
        )

        time.sleep(float(_cfg_get(_get_local_batchflow_cfg(cfg), "startup_sleep", 1.0)))

        client_config = _build_batchflow_torch_client_config(cfg)

        # Make sure the experiment client connects to the service this script launched.
        client_config = type(client_config)(
            **{
                **client_config.__dict__,
                "coordinator_address": deployment_config.coordinator.addr,
            }
        )

        LOGGER.info(
            "running local BatchFlow experiment workload=%s num_jobs=%s",
            workload_name,
            len(job_configs),
        )

        run_batchflow_jobs(
            job_configs=job_configs,
            batchflow_client_config=client_config,
            output_dir=reporter.run_dir,
        )

        reporter.write_summaries_from_step_files(
            jobs=job_configs,
            mode="batchflow",
        )

        LOGGER.info(
            "local BatchFlow experiment complete results_dir=%s",
            reporter.run_dir.resolve(),
        )

    finally:
        stop_all(handles)
        LOGGER.info("local BatchFlow service stopped")


if __name__ == "__main__":
    main()