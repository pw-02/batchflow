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
    BatchflowDeploymentConfig,
    BatchflowSystemConfig,
    JobConfig,
    coordinatorEndpointConfig,
    PytorchSystemConfig,
    WorkerNodeConfig,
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


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _build_batchflow_client(cfg: dict[str, Any] | None) -> BatchflowClientConfig | None:
    if cfg is None:
        return None

    return BatchflowClientConfig(
        prefetch_batches=int(cfg["prefetch_batches"]),
        request_poll_interval_seconds=float(cfg["request_poll_interval_seconds"]),
        fetch_timeout_seconds=float(cfg["fetch_timeout_seconds"]),
        coordinator_timeout_seconds=float(cfg["coordinator_timeout_seconds"]),
        queue_get_timeout_seconds=float(cfg["queue_get_timeout_seconds"]),
        pin_memory=bool(cfg["pin_memory"]),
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
        simulated_processing_delay_ms=float(cfg.get("simulated_processing_delay_ms", 0.0) or 0.0),
        simulated_compute_time_s=float(cfg.get("simulated_compute_time_s", 0.0) or 0.0),
        batchflow_client=_build_batchflow_client(cfg.get("batchflow_client")),
    )


def _build_jobs(cfg: DictConfig) -> tuple[JobConfig, ...]:
    defaults_dict = _to_plain_dict(cfg.workload.get("job_defaults"))
    jobs: list[JobConfig] = []

    for job_cfg in cfg.workload.jobs:
        job_dict = _to_plain_dict(job_cfg)
        merged = _deep_merge(defaults_dict, job_dict)
        jobs.append(_build_job(merged))

    if not jobs:
        raise ValueError("workload must contain at least one job")

    return tuple(jobs)


def _build_system(cfg: DictConfig) -> tuple[str, Any]:
    system_name = str(cfg.system.name)

    if system_name == "pytorch":
        return system_name, PytorchSystemConfig(
            name="pytorch",
            num_workers=int(cfg.system.num_workers),
            persistent_workers=bool(cfg.system.persistent_workers),
        )

    if system_name == "batchflow":
        return system_name, BatchflowSystemConfig(
            name="batchflow",
            coordinator_grpc_max_workers=int(cfg.system.coordinator_grpc_max_workers),
            coordinator_lookahead_default=int(cfg.system.coordinator_lookahead_default),
            scheduler_mode=str(cfg.system.scheduler_mode),
            scheduler_lookahead_candidate_window=int(cfg.system.scheduler_lookahead_candidate_window),
            scheduler_reusable_reuse_threshold=float(cfg.system.scheduler_reusable_reuse_threshold),
            scheduler_reusable_cost_threshold=float(cfg.system.scheduler_reusable_cost_threshold),
            scheduler_ready_ahead_target=int(cfg.system.scheduler_ready_ahead_target),
            scheduling_trainer_feedback_weight=float(cfg.system.scheduling_trainer_feedback_weight),
            worker_count=int(cfg.system.worker_count),
            worker_s3_fetch_threads=int(cfg.system.worker_s3_fetch_threads),
            worker_decode_transform_threads=int(cfg.system.worker_decode_transform_threads),
            worker_poll_interval_seconds=float(cfg.system.worker_poll_interval_seconds),
            worker_transient_storage_backend=str(cfg.system.worker_transient_storage_backend),
        )

    raise ValueError(f"unsupported system.name={system_name!r}")


def _build_deployment(cfg: DictConfig) -> BatchflowDeploymentConfig:
    coordinator_cfg = cfg.deployment.coordinator

    worker_nodes: list[WorkerNodeConfig] = []
    for node_cfg in cfg.deployment.worker_nodes:
        worker_nodes.append(
            WorkerNodeConfig(
                name=str(node_cfg.name),
                host=str(node_cfg.host),
                worker_count=int(node_cfg.worker_count),
                fetch_ports_start=int(node_cfg.fetch_ports_start),
                cache_root_dir=str(node_cfg.cache_root_dir),
                launch_mode=str(node_cfg.launch_mode),
                ssh_user=node_cfg.get("ssh_user"),
                ssh_port=int(node_cfg.get("ssh_port", 22)),
                ssh_key_path=node_cfg.get("ssh_key_path"),
                slurm_partition=node_cfg.get("slurm_partition"),
                slurm_account=node_cfg.get("slurm_account"),
                slurm_time_limit=node_cfg.get("slurm_time_limit"),
                k8s_namespace=node_cfg.get("k8s_namespace"),
                k8s_image=node_cfg.get("k8s_image"),
                extra_env=_to_plain_dict(node_cfg.get("extra_env")),
            )
        )

    return BatchflowDeploymentConfig(
        mode=str(cfg.deployment.mode),
        coordinator=coordinatorEndpointConfig(
            host=str(coordinator_cfg.host),
            port=int(coordinator_cfg.port),
        ),
        coordinator_launch_mode=str(cfg.deployment.coordinator_launch_mode),
        coordinator_work_dir=str(cfg.deployment.coordinator_work_dir),
        coordinator_log_dir=str(cfg.deployment.coordinator_log_dir),
        remote_launcher=str(cfg.deployment.remote_launcher),
        worker_nodes=worker_nodes,
        startup_timeout_seconds=float(cfg.deployment.startup_timeout_seconds),
        shutdown_timeout_seconds=float(cfg.deployment.shutdown_timeout_seconds),
        verify_connectivity=bool(cfg.deployment.verify_connectivity),
    )


@hydra.main(config_path="./config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    jobs = _build_jobs(cfg)
    system_name, system = _build_system(cfg)
    deployment = _build_deployment(cfg) if system_name == "batchflow" else None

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
            pytorch_config=system,
            run_name=workload_name,
        )
    elif system_name == "batchflow":
        result = run_batchflow_jobs(
            job_configs=jobs,
            batchflow_config=system,
            deployment_config=deployment,
            run_name=workload_name,
        )
    else:
        raise ValueError(f"unsupported system_name={system_name!r}")

    if len(jobs) == 1:
        job_name, job_result = next(iter(result.per_job_results.items()))
        reporter.write_single_job_run(
            job_name=job_name,
            step_rows=job_result.step_rows,
            summary_row=job_result.summary_row,
        )
    else:
        per_job_payload: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
        aggregate_samples_per_sec = 0.0
        aggregate_batches_per_sec = 0.0

        for job_name, job_result in result.per_job_results.items():
            per_job_payload[job_name] = (
                job_result.step_rows,
                job_result.summary_row,
            )

            aggregate_samples_per_sec += float(job_result.summary_row.get("samples_per_sec", 0.0) or 0.0)
            aggregate_batches_per_sec += float(job_result.summary_row.get("batches_per_sec", 0.0) or 0.0)

        aggregate_summary = {
            "aggregate_samples_per_sec": aggregate_samples_per_sec,
            "aggregate_batches_per_sec": aggregate_batches_per_sec,
            "mean_samples_per_sec_per_job": aggregate_samples_per_sec / max(1, len(per_job_payload)),
            "mean_batches_per_sec_per_job": aggregate_batches_per_sec / max(1, len(per_job_payload)),
        }

        reporter.write_multi_job_run(
            per_job_results=per_job_payload,
            aggregate_summary=aggregate_summary,
        )

    LOGGER.info("all experiments complete. results in %s", reporter.workload_dir.resolve())


if __name__ == "__main__":
    main()