from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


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
    scheduler_mode: str = "static"  # "static" | "dynamic"

    # Which systems to run for this config
    selected_systems: tuple[str, ...] = (
        "pytorch",
        "batchflow_static",
        "batchflow_dynamic",
    )


@dataclass(frozen=True)
class JobSpec:
    job_name: str
    simulated_compute_time_s: float
    system: str


@dataclass(frozen=True)
class ExperimentBundle:
    """
    One named experiment:
    - shared config
    - job mixes for pytorch / batchflow static / batchflow dynamic
    """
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


def _two_job_fast_slow_bundle() -> ExperimentBundle:
    cfg = _base_config()

    return ExperimentBundle(
        name="two_job_fast_slow",
        config=cfg,
        pytorch_jobs=(
            JobSpec("pytorch_fast", simulated_compute_time_s=0.05, system="pytorch"),
            JobSpec("pytorch_slow", simulated_compute_time_s=0.30, system="pytorch"),
        ),
        batchflow_static_jobs=(
            JobSpec("batchflow_static_fast", simulated_compute_time_s=0.05, system="batchflow_static"),
            JobSpec("batchflow_static_slow", simulated_compute_time_s=0.30, system="batchflow_static"),
        ),
        batchflow_dynamic_jobs=(
            JobSpec("batchflow_dynamic_fast", simulated_compute_time_s=0.05, system="batchflow_dynamic"),
            JobSpec("batchflow_dynamic_slow", simulated_compute_time_s=0.30, system="batchflow_dynamic"),
        ),
    )


def _two_job_closer_speeds_bundle() -> ExperimentBundle:
    cfg = replace(
        _base_config(),
        total_batchflow_workers=2,
        scheduler_ready_ahead_target=8,
    )

    return ExperimentBundle(
        name="two_job_closer_speeds",
        config=cfg,
        pytorch_jobs=(
            JobSpec("pytorch_med1", simulated_compute_time_s=30.0, system="pytorch"),
            JobSpec("pytorch_med2", simulated_compute_time_s=80.0, system="pytorch"),
        ),
        batchflow_static_jobs=(
            JobSpec("batchflow_static_med1", simulated_compute_time_s=30.0, system="batchflow_static"),
            JobSpec("batchflow_static_med2", simulated_compute_time_s=80.0, system="batchflow_static"),
        ),
        batchflow_dynamic_jobs=(
            JobSpec("batchflow_dynamic_med1", simulated_compute_time_s=30.0, system="batchflow_dynamic"),
            JobSpec("batchflow_dynamic_med2", simulated_compute_time_s=80.0, system="batchflow_dynamic"),
        ),
    )


def _three_job_mixed_bundle() -> ExperimentBundle:
    cfg = replace(
        _base_config(),
        total_batchflow_workers=3,
        scheduler_ready_ahead_target=10,
        num_steps=30,
    )

    return ExperimentBundle(
        name="three_job_mixed",
        config=cfg,
        pytorch_jobs=(
            JobSpec("pytorch_fast", simulated_compute_time_s=10.0, system="pytorch"),
            JobSpec("pytorch_med", simulated_compute_time_s=50.0, system="pytorch"),
            JobSpec("pytorch_slow", simulated_compute_time_s=120.0, system="pytorch"),
        ),
        batchflow_static_jobs=(
            JobSpec("batchflow_static_fast", simulated_compute_time_s=10.0, system="batchflow_static"),
            JobSpec("batchflow_static_med", simulated_compute_time_s=50.0, system="batchflow_static"),
            JobSpec("batchflow_static_slow", simulated_compute_time_s=120.0, system="batchflow_static"),
        ),
        batchflow_dynamic_jobs=(
            JobSpec("batchflow_dynamic_fast", simulated_compute_time_s=10.0, system="batchflow_dynamic"),
            JobSpec("batchflow_dynamic_med", simulated_compute_time_s=50.0, system="batchflow_dynamic"),
            JobSpec("batchflow_dynamic_slow", simulated_compute_time_s=120.0, system="batchflow_dynamic"),
        ),
    )


def _batchflow_only_fast_slow_bundle() -> ExperimentBundle:
    cfg = replace(
        _base_config(),
        selected_systems=("batchflow_static", "batchflow_dynamic"),
        total_batchflow_workers=2,
    )

    return ExperimentBundle(
        name="batchflow_only_fast_slow",
        config=cfg,
        pytorch_jobs=(),
        batchflow_static_jobs=(
            JobSpec("batchflow_static_fast", simulated_compute_time_s=10.0, system="batchflow_static"),
            JobSpec("batchflow_static_slow", simulated_compute_time_s=120.0, system="batchflow_static"),
        ),
        batchflow_dynamic_jobs=(
            JobSpec("batchflow_dynamic_fast", simulated_compute_time_s=10.0, system="batchflow_dynamic"),
            JobSpec("batchflow_dynamic_slow", simulated_compute_time_s=120.0, system="batchflow_dynamic"),
        ),
    )


def experiment_registry() -> dict[str, ExperimentBundle]:
    bundles = [
        _two_job_fast_slow_bundle(),
        _two_job_closer_speeds_bundle(),
        _three_job_mixed_bundle(),
        _batchflow_only_fast_slow_bundle(),
    ]
    return {bundle.name: bundle for bundle in bundles}