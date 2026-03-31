from __future__ import annotations

import json
import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.common.io import ExperimentCsvWriters
from experiments.config.types import (
    BatchflowClientConfig,
    BatchflowDeploymentConfig,
    BatchflowSystemConfig,
    JobConfig,
    PytorchSystemConfig,
    WorkerNodeConfig,
    PlannerEndpointConfig,
)
from experiments.runners.batchflow_runner import run_batchflow_jobs
from experiments.runners.pytorch_runner import run_pytorch_jobs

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
        planner_timeout_seconds=float(cfg["planner_timeout_seconds"]),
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
    defaults_dict = _to_plain_dict(cfg.experiment.get("defaults"))
    jobs: list[JobConfig] = []

    for job_cfg in cfg.experiment.jobs:
        job_dict = _to_plain_dict(job_cfg)
        merged = _deep_merge(defaults_dict, job_dict)
        jobs.append(_build_job(merged))

    if not jobs:
        raise ValueError("experiment must contain at least one job")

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
            planner_grpc_max_workers=int(cfg.system.planner_grpc_max_workers),
            planner_lookahead_default=int(cfg.system.planner_lookahead_default),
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
    planner_cfg = cfg.deployment.planner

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
        planner=PlannerEndpointConfig(
            host=str(planner_cfg.host),
            port=int(planner_cfg.port),
        ),
        planner_launch_mode=str(cfg.deployment.planner_launch_mode),
        planner_work_dir=str(cfg.deployment.planner_work_dir),
        planner_log_dir=str(cfg.deployment.planner_log_dir),
        remote_launcher=str(cfg.deployment.remote_launcher),
        worker_nodes=worker_nodes,
        startup_timeout_seconds=float(cfg.deployment.startup_timeout_seconds),
        shutdown_timeout_seconds=float(cfg.deployment.shutdown_timeout_seconds),
        verify_connectivity=bool(cfg.deployment.verify_connectivity),
    )


def _base_metadata(
    *,
    run_id: str,
    run_timestamp: str,
    experiment_name: str,
    experiment_config_name: str,
    runner_name: str,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "run_timestamp": run_timestamp,
        "experiment_name": experiment_name,
        "experiment_config_name": experiment_config_name,
        "runner": runner_name,
    }


def _system_to_json(system: Any) -> str:
    if hasattr(system, "to_dict"):
        return json.dumps(system.to_dict, sort_keys=True)
    raise TypeError(f"system object has no to_dict: {type(system).__name__}")


def _deployment_to_json(deployment: BatchflowDeploymentConfig | None) -> str | None:
    if deployment is None:
        return None

    payload = {
        "mode": deployment.mode,
        "planner": {
            "host": deployment.planner.host,
            "port": deployment.planner.port,
        },
        "planner_launch_mode": deployment.planner_launch_mode,
        "planner_work_dir": deployment.planner_work_dir,
        "planner_log_dir": deployment.planner_log_dir,
        "remote_launcher": deployment.remote_launcher,
        "worker_nodes": [
            {
                "name": n.name,
                "host": n.host,
                "worker_count": n.worker_count,
                "fetch_ports_start": n.fetch_ports_start,
                "cache_root_dir": n.cache_root_dir,
                "launch_mode": n.launch_mode,
                "ssh_user": n.ssh_user,
                "ssh_port": n.ssh_port,
                "ssh_key_path": n.ssh_key_path,
                "slurm_partition": n.slurm_partition,
                "slurm_account": n.slurm_account,
                "slurm_time_limit": n.slurm_time_limit,
                "k8s_namespace": n.k8s_namespace,
                "k8s_image": n.k8s_image,
                "extra_env": n.extra_env,
            }
            for n in deployment.worker_nodes
        ],
        "startup_timeout_seconds": deployment.startup_timeout_seconds,
        "shutdown_timeout_seconds": deployment.shutdown_timeout_seconds,
        "verify_connectivity": deployment.verify_connectivity,
    }
    return json.dumps(payload, sort_keys=True)


def _job_to_dict(job: JobConfig) -> dict[str, Any]:
    return {
        "name": job.name,
        "dataset_name": job.dataset_name,
        "dataset_version": job.dataset_version,
        "dataset_uri": job.dataset_uri,
        "split": job.split,
        "region_name": job.region_name,
        "model_name": job.model_name,
        "transform_name": job.transform_name,
        "batch_size": job.batch_size,
        "num_steps": job.num_steps,
        "warmup_steps": job.warmup_steps,
        "learning_rate": job.learning_rate,
        "seed": job.seed,
        "shuffle": job.shuffle,
        "drop_last": job.drop_last,
        "device": job.device,
        "use_amp": job.use_amp,
        "simulated_processing_delay_ms": job.simulated_processing_delay_ms,
        "simulated_compute_time_s": job.simulated_compute_time_s,
        "batchflow_client": (
            None
            if job.batchflow_client is None
            else {
                "prefetch_batches": job.batchflow_client.prefetch_batches,
                "request_poll_interval_seconds": job.batchflow_client.request_poll_interval_seconds,
                "fetch_timeout_seconds": job.batchflow_client.fetch_timeout_seconds,
                "planner_timeout_seconds": job.batchflow_client.planner_timeout_seconds,
                "queue_get_timeout_seconds": job.batchflow_client.queue_get_timeout_seconds,
                "pin_memory": job.batchflow_client.pin_memory,
            }
        ),
    }


@hydra.main(config_path="../conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    mp.freeze_support()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    jobs = _build_jobs(cfg)
    system_name, system = _build_system(cfg)
    deployment = _build_deployment(cfg) if system_name == "batchflow" else None

    is_single_job = len(jobs) == 1
    experiment_name = "benchmark_single_job" if is_single_job else "benchmark_multi_job"
    experiment_config_name = str(cfg.experiment.name)
    parent_run_name = str(cfg.experiment.name)

    results_dir = Path(cfg.experiment.results_dir)
    out_dir = results_dir / experiment_name

    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info(
        "starting experiment config=%s system=%s num_jobs=%s",
        cfg.experiment.name,
        system_name,
        len(jobs),
    )

    try:
        if system_name == "pytorch":
            result = run_pytorch_jobs(
                job_configs=jobs,
                pytorch_config=system,
                run_name=parent_run_name,
            )
            runner_name = "pytorch"
        elif system_name == "batchflow":
            result = run_batchflow_jobs(
                job_configs=jobs,
                batchflow_config=system,
                deployment_config=deployment,
                run_name=parent_run_name,
            )
            runner_name = "batchflow"
        else:
            raise ValueError(f"unsupported system_name={system_name!r}")

        common = _base_metadata(
            run_id=run_id,
            run_timestamp=run_timestamp,
            experiment_name=experiment_name,
            experiment_config_name=experiment_config_name,
            runner_name=runner_name,
        )

        system_config_json = _system_to_json(system)
        deployment_config_json = _deployment_to_json(deployment)

        if is_single_job:
            only_name, only_result = next(iter(result.per_job_results.items()))

            for row in only_result.step_rows:
                row.update(common)
                row["run_name"] = only_name

            summary = dict(only_result.summary_row)
            summary.update(common)
            summary["run_name"] = only_name
            summary["system_config"] = system_config_json
            summary["job_config"] = json.dumps(_job_to_dict(jobs[0]), sort_keys=True)
            if deployment_config_json is not None:
                summary["deployment_config"] = deployment_config_json

            writers.log_step_rows(only_result.step_rows)
            writers.log_summary_row(summary)
            writers.flush()

        else:
            aggregate_samples_per_sec = 0.0
            aggregate_batches_per_sec = 0.0
            num_jobs = len(result.per_job_results)

            for job_name, job_result in result.per_job_results.items():
                for row in job_result.step_rows:
                    row.update(common)
                    row["parent_run_name"] = parent_run_name

                summary = dict(job_result.summary_row)
                summary.update(common)
                summary["parent_run_name"] = parent_run_name
                summary["system_config"] = system_config_json
                if deployment_config_json is not None:
                    summary["deployment_config"] = deployment_config_json

                writers.log_step_rows(job_result.step_rows)
                writers.log_summary_row(summary)
                writers.flush()

                aggregate_samples_per_sec += float(summary.get("samples_per_sec", 0.0) or 0.0)
                aggregate_batches_per_sec += float(summary.get("batches_per_sec", 0.0) or 0.0)

            aggregate_summary = {
                **common,
                "run_name": parent_run_name,
                "num_jobs": num_jobs,
                "aggregate_samples_per_sec": aggregate_samples_per_sec,
                "aggregate_batches_per_sec": aggregate_batches_per_sec,
                "mean_samples_per_sec_per_job": aggregate_samples_per_sec / max(1, num_jobs),
                "mean_batches_per_sec_per_job": aggregate_batches_per_sec / max(1, num_jobs),
                "system_config": system_config_json,
            }
            if deployment_config_json is not None:
                aggregate_summary["deployment_config"] = deployment_config_json

            writers.log_aggregate_summary_row(aggregate_summary)
            writers.flush()

    finally:
        writers.close()

    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()