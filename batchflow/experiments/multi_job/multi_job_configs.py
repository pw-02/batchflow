from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from batchflow.experiments.common.job_types import JobSpec


@dataclass(frozen=True)
class MultiJobExperimentConfig:
    dataset_name: str
    dataset_version: str
    dataset_uri: str
    split: str
    region_name: str | None

    batch_size: int
    learning_rate: float
    num_steps: int
    warmup_steps: int
    seed: int

    transform_name: str
    simulated_processing_delay_ms: float = 0.0

    planner_addr: str = "127.0.0.1:50051"
    planner_port: int = 50051
    tmp_dir: Path = Path("tmp")
    results_dir: Path = Path("results")

    batchflow_lookahead_batches: int = 64
    batchflow_prefetch_batches: int = 8

    total_batchflow_workers: int = 2
    batchflow_worker_fetch_ports_start: int = 60061

    batchflow_s3_threads: int = 4
    batchflow_decode_transform_threads: int = 4
    batchflow_worker_poll_interval_seconds: float = 0.02
    transient_storage_backend: str = "memory"

    scheduler_ready_ahead_target: int = 8
    scheduler_mode: str = "static"

    selected_systems: tuple[str, ...] = (
        "pytorch",
        "batchflow_static",
        "batchflow_dynamic",
    )


@dataclass(frozen=True)
class MultiJobExperimentBundle:
    name: str
    config: MultiJobExperimentConfig
    pytorch_jobs: tuple[JobSpec, ...]
    batchflow_static_jobs: tuple[JobSpec, ...]
    batchflow_dynamic_jobs: tuple[JobSpec, ...]


def _base_config() -> MultiJobExperimentConfig:
    return MultiJobExperimentConfig(
        dataset_name="cifar10-s3",
        dataset_version="v1",
        dataset_uri="s3://sdl-cifar10",
        split="train",
        region_name="us-west-2",
        batch_size=16,
        learning_rate=1e-3,
        num_steps=25,
        warmup_steps=3,
        seed=123,
        transform_name="imagenet_train",
        simulated_processing_delay_ms=0.0,
        planner_addr="127.0.0.1:50051",
        planner_port=50051,
        tmp_dir=Path("tmp"),
        results_dir=Path("results"),
        batchflow_lookahead_batches=64,
        batchflow_prefetch_batches=8,
        total_batchflow_workers=2,
        batchflow_worker_fetch_ports_start=60061,
        batchflow_s3_threads=4,
        batchflow_decode_transform_threads=4,
        batchflow_worker_poll_interval_seconds=0.02,
        transient_storage_backend="memory",
        scheduler_ready_ahead_target=8,
        scheduler_mode="static",
        selected_systems=("pytorch", "batchflow_static", "batchflow_dynamic"),
    )


def _two_job_fast_slow_simulated() -> MultiJobExperimentBundle:
    cfg = _base_config()

    return MultiJobExperimentBundle(
        name="two_job_fast_slow_simulated",
        config=cfg,
        pytorch_jobs=(
            JobSpec(
                job_name="pytorch_fast",
                system="pytorch",
                compute_mode="simulated",
                simulated_compute_time_ms=10.0,
            ),
            JobSpec(
                job_name="pytorch_slow",
                system="pytorch",
                compute_mode="simulated",
                simulated_compute_time_ms=120.0,
            ),
        ),
        batchflow_static_jobs=(
            JobSpec(
                job_name="batchflow_static_fast",
                system="batchflow_static",
                compute_mode="simulated",
                simulated_compute_time_ms=10.0,
            ),
            JobSpec(
                job_name="batchflow_static_slow",
                system="batchflow_static",
                compute_mode="simulated",
                simulated_compute_time_ms=120.0,
            ),
        ),
        batchflow_dynamic_jobs=(
            JobSpec(
                job_name="batchflow_dynamic_fast",
                system="batchflow_dynamic",
                compute_mode="simulated",
                simulated_compute_time_ms=10.0,
            ),
            JobSpec(
                job_name="batchflow_dynamic_slow",
                system="batchflow_dynamic",
                compute_mode="simulated",
                simulated_compute_time_ms=120.0,
            ),
        ),
    )


def _three_job_mixed_simulated() -> MultiJobExperimentBundle:
    cfg = replace(
        _base_config(),
        total_batchflow_workers=3,
        scheduler_ready_ahead_target=10,
        num_steps=30,
    )

    return MultiJobExperimentBundle(
        name="three_job_mixed_simulated",
        config=cfg,
        pytorch_jobs=(
            JobSpec(
                job_name="pytorch_fast",
                system="pytorch",
                compute_mode="simulated",
                simulated_compute_time_ms=10.0,
            ),
            JobSpec(
                job_name="pytorch_med",
                system="pytorch",
                compute_mode="simulated",
                simulated_compute_time_ms=50.0,
            ),
            JobSpec(
                job_name="pytorch_slow",
                system="pytorch",
                compute_mode="simulated",
                simulated_compute_time_ms=120.0,
            ),
        ),
        batchflow_static_jobs=(
            JobSpec(
                job_name="batchflow_static_fast",
                system="batchflow_static",
                compute_mode="simulated",
                simulated_compute_time_ms=10.0,
            ),
            JobSpec(
                job_name="batchflow_static_med",
                system="batchflow_static",
                compute_mode="simulated",
                simulated_compute_time_ms=50.0,
            ),
            JobSpec(
                job_name="batchflow_static_slow",
                system="batchflow_static",
                compute_mode="simulated",
                simulated_compute_time_ms=120.0,
            ),
        ),
        batchflow_dynamic_jobs=(
            JobSpec(
                job_name="batchflow_dynamic_fast",
                system="batchflow_dynamic",
                compute_mode="simulated",
                simulated_compute_time_ms=10.0,
            ),
            JobSpec(
                job_name="batchflow_dynamic_med",
                system="batchflow_dynamic",
                compute_mode="simulated",
                simulated_compute_time_ms=50.0,
            ),
            JobSpec(
                job_name="batchflow_dynamic_slow",
                system="batchflow_dynamic",
                compute_mode="simulated",
                simulated_compute_time_ms=120.0,
            ),
        ),
    )


def _two_job_real_models() -> MultiJobExperimentBundle:
    cfg = replace(
        _base_config(),
        num_steps=20,
        total_batchflow_workers=2,
        scheduler_ready_ahead_target=8,
    )

    return MultiJobExperimentBundle(
        name="two_job_real_models",
        config=cfg,
        pytorch_jobs=(
            JobSpec(
                job_name="pytorch_resnet18",
                system="pytorch",
                compute_mode="real_model",
                model_name="resnet18",
            ),
            JobSpec(
                job_name="pytorch_resnet50",
                system="pytorch",
                compute_mode="real_model",
                model_name="resnet50",
            ),
        ),
        batchflow_static_jobs=(
            JobSpec(
                job_name="batchflow_static_resnet18",
                system="batchflow_static",
                compute_mode="real_model",
                model_name="resnet18",
            ),
            JobSpec(
                job_name="batchflow_static_resnet50",
                system="batchflow_static",
                compute_mode="real_model",
                model_name="resnet50",
            ),
        ),
        batchflow_dynamic_jobs=(
            JobSpec(
                job_name="batchflow_dynamic_resnet18",
                system="batchflow_dynamic",
                compute_mode="real_model",
                model_name="resnet18",
            ),
            JobSpec(
                job_name="batchflow_dynamic_resnet50",
                system="batchflow_dynamic",
                compute_mode="real_model",
                model_name="resnet50",
            ),
        ),
    )


def _four_job_real_models_batchflow_only() -> MultiJobExperimentBundle:
    cfg = replace(
        _base_config(),
        selected_systems=("batchflow_static", "batchflow_dynamic"),
        total_batchflow_workers=4,
        scheduler_ready_ahead_target=12,
        num_steps=20,
    )

    return MultiJobExperimentBundle(
        name="four_job_real_models_batchflow_only",
        config=cfg,
        pytorch_jobs=(),
        batchflow_static_jobs=(
            JobSpec(
                job_name="batchflow_static_resnet18",
                system="batchflow_static",
                compute_mode="real_model",
                model_name="resnet18",
            ),
            JobSpec(
                job_name="batchflow_static_resnet50",
                system="batchflow_static",
                compute_mode="real_model",
                model_name="resnet50",
            ),
            JobSpec(
                job_name="batchflow_static_mobilenet_v3_small",
                system="batchflow_static",
                compute_mode="real_model",
                model_name="mobilenet_v3_small",
            ),
            JobSpec(
                job_name="batchflow_static_vgg16",
                system="batchflow_static",
                compute_mode="real_model",
                model_name="vgg16",
            ),
        ),
        batchflow_dynamic_jobs=(
            JobSpec(
                job_name="batchflow_dynamic_resnet18",
                system="batchflow_dynamic",
                compute_mode="real_model",
                model_name="resnet18",
            ),
            JobSpec(
                job_name="batchflow_dynamic_resnet50",
                system="batchflow_dynamic",
                compute_mode="real_model",
                model_name="resnet50",
            ),
            JobSpec(
                job_name="batchflow_dynamic_mobilenet_v3_small",
                system="batchflow_dynamic",
                compute_mode="real_model",
                model_name="mobilenet_v3_small",
            ),
            JobSpec(
                job_name="batchflow_dynamic_vgg16",
                system="batchflow_dynamic",
                compute_mode="real_model",
                model_name="vgg16",
            ),
        ),
    )


def experiment_registry() -> dict[str, MultiJobExperimentBundle]:
    bundles = [
        _two_job_fast_slow_simulated(),
        _three_job_mixed_simulated(),
        _two_job_real_models(),
        _four_job_real_models_batchflow_only(),
    ]
    return {bundle.name: bundle for bundle in bundles}