from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from experiments.common.job_types import JobSpec


@dataclass(frozen=True)
class SingleJobExperimentConfig:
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

    batchflow_worker_fetch_ports_start: int = 60061
    batchflow_s3_threads: int = 4
    batchflow_decode_transform_threads: int = 4
    batchflow_worker_poll_interval_seconds: float = 0.02
    transient_storage_backend: str = "memory"

    scheduler_ready_ahead_target: int = 8

    selected_systems: tuple[str, ...] = (
        "pytorch",
        "batchflow",
    )


@dataclass(frozen=True)
class SingleJobRunSpec:
    """
    One run within a single-job experiment bundle.

    Uses the shared JobSpec so compute mode / model selection stays consistent
    with the multi-job experiments.
    """
    run_name: str
    job_spec: JobSpec
    pytorch_num_workers: int = 0
    pytorch_persistent_workers: bool = False
    batchflow_worker_count: int = 1


@dataclass(frozen=True)
class SingleJobExperimentBundle:
    name: str
    config: SingleJobExperimentConfig
    run_specs: tuple[SingleJobRunSpec, ...]


def _base_config() -> SingleJobExperimentConfig:
    return SingleJobExperimentConfig(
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
        batchflow_worker_fetch_ports_start=60061,
        batchflow_s3_threads=4,
        batchflow_decode_transform_threads=4,
        batchflow_worker_poll_interval_seconds=0.02,
        transient_storage_backend="memory",
        scheduler_ready_ahead_target=8,
        selected_systems=("pytorch", "batchflow"),
    )


def _single_job_baselines() -> SingleJobExperimentBundle:
    cfg = _base_config()

    return SingleJobExperimentBundle(
        name="single_job_baselines",
        config=cfg,
        run_specs=(
            SingleJobRunSpec(
                run_name="pytorch_nw0",
                job_spec=JobSpec(
                    job_name="pytorch_nw0",
                    system="pytorch",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                pytorch_num_workers=0,
                pytorch_persistent_workers=False,
            ),
            SingleJobRunSpec(
                run_name="batchflow_w1",
                job_spec=JobSpec(
                    job_name="batchflow_w1",
                    system="batchflow",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                batchflow_worker_count=1,
            ),
            SingleJobRunSpec(
                run_name="batchflow_w2",
                job_spec=JobSpec(
                    job_name="batchflow_w2",
                    system="batchflow",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                batchflow_worker_count=2,
            ),
        ),
    )


def _single_job_pytorch_worker_sweep() -> SingleJobExperimentBundle:
    cfg = _base_config()

    return SingleJobExperimentBundle(
        name="single_job_pytorch_worker_sweep",
        config=cfg,
        run_specs=(
            SingleJobRunSpec(
                run_name="pytorch_nw0",
                job_spec=JobSpec(
                    job_name="pytorch_nw0",
                    system="pytorch",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                pytorch_num_workers=0,
                pytorch_persistent_workers=False,
            ),
            SingleJobRunSpec(
                run_name="pytorch_nw2",
                job_spec=JobSpec(
                    job_name="pytorch_nw2",
                    system="pytorch",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                pytorch_num_workers=2,
                pytorch_persistent_workers=True,
            ),
            SingleJobRunSpec(
                run_name="pytorch_nw4",
                job_spec=JobSpec(
                    job_name="pytorch_nw4",
                    system="pytorch",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                pytorch_num_workers=4,
                pytorch_persistent_workers=True,
            ),
        ),
    )

def _single_job_batchflow_one_worker() -> SingleJobExperimentBundle:
    cfg = replace(
        _base_config(),
        selected_systems=("batchflow",),
    )

    return SingleJobExperimentBundle(
        name="single_job_batchflow_one_worker",
        config=cfg,
        run_specs=(
            SingleJobRunSpec(
                run_name="batchflow_w1",
                job_spec=JobSpec(
                    job_name="batchflow_w1",
                    system="batchflow",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                batchflow_worker_count=1,
            ),
        ),
    )

def _single_job_batchflow_worker_sweep() -> SingleJobExperimentBundle:
    cfg = replace(
        _base_config(),
        selected_systems=("batchflow",),
    )

    return SingleJobExperimentBundle(
        name="single_job_batchflow_worker_sweep",
        config=cfg,
        run_specs=(
            SingleJobRunSpec(
                run_name="batchflow_w1",
                job_spec=JobSpec(
                    job_name="batchflow_w1",
                    system="batchflow",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                batchflow_worker_count=1,
            ),
            SingleJobRunSpec(
                run_name="batchflow_w2",
                job_spec=JobSpec(
                    job_name="batchflow_w2",
                    system="batchflow",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                batchflow_worker_count=2,
            ),
            SingleJobRunSpec(
                run_name="batchflow_w4",
                job_spec=JobSpec(
                    job_name="batchflow_w4",
                    system="batchflow",
                    compute_mode="real_model",
                    model_name="tiny",
                ),
                batchflow_worker_count=4,
            ),
        ),
    )


def experiment_registry() -> dict[str, SingleJobExperimentBundle]:
    bundles = [
            _single_job_baselines(),
            _single_job_pytorch_worker_sweep(),
            _single_job_batchflow_worker_sweep(),
             _single_job_batchflow_one_worker(),
    ]
    return {bundle.name: bundle for bundle in bundles}