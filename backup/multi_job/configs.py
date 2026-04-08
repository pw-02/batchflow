from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union

import torch

from experiments.common.workload_utils import MODEL_GPU_TIME_MAP, MODEL_TRANSFORM_MAP
from experiments.config.types import (
    BatchflowSystemConfig,
    ExecutionConfig,
    PytorchSystemConfig,
    WorkloadConfig,
)

SystemConfig = Union[PytorchSystemConfig, BatchflowSystemConfig]
SystemName = Literal["pytorch", "batchflow"]
JobLaunchMode = Literal["thread", "process"]

DEFAULT_EXPERIMENT_NAME = "benchmark_multi_job"
DEFAULT_RESULTS_ROOT = Path("results")

IMAGENET_DATASET_NAME = "imagenet1k-sdl"
IMAGENET_DATASET_VERSION = "v1"
IMAGENET_DATASET_URI = "s3://imagenet1k-sdl"
IMAGENET_REGION = "us-west-2"
IMAGENET_SPLIT = "train"

FOUR_MODEL_SUITE = (
    "resnet18",
    "mobilenet_v3_small",
    "resnet50",
    "vgg16",
)

FOUR_GPU_DEVICES = (
    "cuda:0",
    "cuda:1",
    "cuda:2",
    "cuda:3",
)


@dataclass(frozen=True)
class JobSpec:
    workload: WorkloadConfig
    device: str | None = None
    use_amp: bool | None = None
    simulated_compute_time_s: float = 0.0


@dataclass(frozen=True)
class MultiJobSpec:
    run_name: str
    system_name: SystemName
    job_specs: tuple[JobSpec, ...]
    execution: ExecutionConfig
    system: SystemConfig
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    experiment_config_name: str = "default"
    results_root: Path = DEFAULT_RESULTS_ROOT
    job_launch_mode: JobLaunchMode = "process"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_execution(*, device: str | None = None) -> ExecutionConfig:
    return ExecutionConfig(
        device=device or default_device(),
        use_amp=None,
        results_dir=DEFAULT_RESULTS_ROOT,
    )


def build_workload(
    *,
    model_name: str,
    transform_name: str,
    batch_size: int,
    num_steps: int,
    warmup_steps: int,
    learning_rate: float,
    seed: int,
    dataset_name: str = IMAGENET_DATASET_NAME,
    dataset_version: str = IMAGENET_DATASET_VERSION,
    dataset_uri: str = IMAGENET_DATASET_URI,
    split: str = IMAGENET_SPLIT,
    region_name: str | None = IMAGENET_REGION,
) -> WorkloadConfig:
    return WorkloadConfig(
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        dataset_uri=dataset_uri,
        split=split,
        region_name=region_name,
        model_name=model_name,
        transform_name=transform_name,
        batch_size=batch_size,
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        seed=seed,
        shuffle=True,
        drop_last=False,
    )


def build_multi_job_spec(
    *,
    run_name: str,
    system_name: SystemName,
    job_specs: tuple[JobSpec, ...],
    system: SystemConfig,
    execution: ExecutionConfig | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    experiment_config_name: str = "default",
    job_launch_mode: JobLaunchMode = "process",
) -> MultiJobSpec:
    return MultiJobSpec(
        run_name=run_name,
        system_name=system_name,
        job_specs=job_specs,
        execution=execution or build_execution(),
        system=system,
        experiment_name=experiment_name,
        experiment_config_name=experiment_config_name,
        results_root=DEFAULT_RESULTS_ROOT,
        job_launch_mode=job_launch_mode,
    )


def build_pytorch_system(
    *,
    num_workers: int,
    persistent_workers: bool,
) -> PytorchSystemConfig:
    return PytorchSystemConfig(
        num_workers=num_workers,
        persistent_workers=(persistent_workers if num_workers > 0 else False),
    )


def build_batchflow_system(
    *,
    worker_count: int,
    worker_launch_mode: str,
    scheduler_mode: str,
) -> BatchflowSystemConfig:
    return BatchflowSystemConfig(
        planner_grpc_max_workers=8,
        planner_lookahead_default=64,
        scheduler_mode=scheduler_mode,
        scheduler_lookahead_candidate_window=32,
        scheduler_reusable_reuse_threshold=1.0,
        scheduler_reusable_cost_threshold=8.0,
        scheduler_ready_ahead_target=16,
        scheduling_trainer_feedback_weight=(
            100.0 if scheduler_mode == "trainer_feedback" else 0.5
        ),
        torch_dataset_prefetch_batches=16,
        torch_dataset_request_poll_interval_seconds=0.05,
        torch_dataset_fetch_timeout_seconds=30.0,
        torch_dataset_planner_timeout_seconds=50.0,
        torch_dataset_queue_get_timeout_seconds=0.5,
        torch_dataset_pin_memory=torch.cuda.is_available(),
        worker_count=worker_count,
        worker_launch_mode=worker_launch_mode,
        worker_s3_fetch_threads=4,
        worker_decode_transform_threads=4,
    )


def build_pytorch_job_specs_for_four_models(
    *,
    devices: tuple[str, ...],
    batch_size: int,
    num_steps: int,
    simulated_gpu_time: bool,
) -> tuple[JobSpec, ...]:
    return tuple(
        JobSpec(
            workload=build_workload(
                model_name=model_name,
                transform_name=MODEL_TRANSFORM_MAP[model_name],
                batch_size=batch_size,
                num_steps=num_steps,
                warmup_steps=10,
                learning_rate=1e-3,
                seed=123 + i,
            ),
            device=device,
            use_amp=None,
            simulated_compute_time_s=(
                float(MODEL_GPU_TIME_MAP[model_name]) if simulated_gpu_time else 0.0
            ),
        )
        for i, (model_name, device) in enumerate(zip(FOUR_MODEL_SUITE, devices))
    )


def build_batchflow_job_specs_for_four_models(
    *,
    devices: tuple[str, ...],
    batch_size: int,
    num_steps: int,
    simulated_gpu_time: bool,
    shared_transform: str = "imagenet_train",
) -> tuple[JobSpec, ...]:
    return tuple(
        JobSpec(
            workload=build_workload(
                model_name=model_name,
                transform_name=shared_transform,
                batch_size=batch_size,
                num_steps=num_steps,
                warmup_steps=10,
                learning_rate=1e-3,
                seed=123 + i,
            ),
            device=device,
            use_amp=None,
            simulated_compute_time_s=(
                float(MODEL_GPU_TIME_MAP[model_name]) if simulated_gpu_time else 0.0
            ),
        )
        for i, (model_name, device) in enumerate(zip(FOUR_MODEL_SUITE, devices))
    )


def pytorch_four_model_jobs_simulated_gpu_time(
    *,
    num_workers: int = 8,
    persistent_workers: bool = True,
    num_steps: int = 200,
    batch_size: int = 128,
) -> tuple[MultiJobSpec, ...]:
    execution = build_execution(device="cuda:0")

    job_specs = build_pytorch_job_specs_for_four_models(
        devices=("cuda:0", "cuda:0", "cuda:0", "cuda:0"),
        batch_size=batch_size,
        num_steps=num_steps,
        simulated_gpu_time=True,
    )

    persist_suffix = "_persist" if persistent_workers and num_workers > 0 else ""

    return (
        build_multi_job_spec(
            run_name=f"pytorch_four_model_jobs_simgpu_nw{num_workers}{persist_suffix}",
            system_name="pytorch",
            job_specs=job_specs,
            execution=execution,
            system=build_pytorch_system(
                num_workers=num_workers,
                persistent_workers=persistent_workers,
            ),
            experiment_config_name="pytorch_four_model_jobs_simulated_gpu_time",
            job_launch_mode="process",
        ),
    )


def batchflow_four_model_jobs_simulated_gpu_time(
    *,
    worker_count: int = 4,
    worker_launch_mode: str = "process",
    scheduler_mode: str = "planner_adaptive",
    job_launch_mode: JobLaunchMode = "process",
    num_steps: int = 200,
    batch_size: int = 128,
) -> tuple[MultiJobSpec, ...]:
    device = "cpu"
    execution = build_execution(device=device)

    job_specs = build_batchflow_job_specs_for_four_models(
        devices=(device, device, device, device),
        batch_size=batch_size,
        num_steps=num_steps,
        simulated_gpu_time=True,
    )

    return (
        build_multi_job_spec(
            run_name=(
                f"batchflow_four_model_jobs_simgpu_"
                f"{scheduler_mode}_"
                f"workers{worker_count}_"
                f"{worker_launch_mode}_"
                f"jobs{job_launch_mode}"
            ),
            system_name="batchflow",
            job_specs=job_specs,
            execution=execution,
            system=build_batchflow_system(
                worker_count=worker_count,
                worker_launch_mode=worker_launch_mode,
                scheduler_mode=scheduler_mode,
            ),
            experiment_config_name="batchflow_four_model_jobs_simulated_gpu_time",
            job_launch_mode=job_launch_mode,
        ),
    )


def pytorch_four_model_jobs_four_gpu(
    *,
    num_workers: int = 4,
    persistent_workers: bool = True,
    num_steps: int = 200,
    batch_size: int = 128,
) -> tuple[MultiJobSpec, ...]:
    execution = build_execution(device="auto")

    job_specs = build_pytorch_job_specs_for_four_models(
        devices=FOUR_GPU_DEVICES,
        batch_size=batch_size,
        num_steps=num_steps,
        simulated_gpu_time=False,
    )

    persist_suffix = "_persist" if persistent_workers and num_workers > 0 else ""

    return (
        build_multi_job_spec(
            run_name=f"pytorch_four_model_jobs_4gpu_nw{num_workers}{persist_suffix}",
            system_name="pytorch",
            job_specs=job_specs,
            execution=execution,
            system=build_pytorch_system(
                num_workers=num_workers,
                persistent_workers=persistent_workers,
            ),
            experiment_config_name="pytorch_four_model_jobs_four_gpu",
            job_launch_mode="process",
        ),
    )


def batchflow_four_model_jobs_four_gpu(
    *,
    worker_count: int = 4,
    worker_launch_mode: str = "process",
    scheduler_mode: str = "planner_adaptive",
    job_launch_mode: JobLaunchMode = "process",
    num_steps: int = 200,
    batch_size: int = 128,
) -> tuple[MultiJobSpec, ...]:
    execution = build_execution(device="auto")

    job_specs = build_batchflow_job_specs_for_four_models(
        devices=FOUR_GPU_DEVICES,
        batch_size=batch_size,
        num_steps=num_steps,
        simulated_gpu_time=False,
    )

    return (
        build_multi_job_spec(
            run_name=(
                f"batchflow_four_model_jobs_4gpu_"
                f"{scheduler_mode}_"
                f"workers{worker_count}_"
                f"{worker_launch_mode}_"
                f"jobs{job_launch_mode}"
            ),
            system_name="batchflow",
            job_specs=job_specs,
            execution=execution,
            system=build_batchflow_system(
                worker_count=worker_count,
                worker_launch_mode=worker_launch_mode,
                scheduler_mode=scheduler_mode,
            ),
            experiment_config_name="batchflow_four_model_jobs_four_gpu",
            job_launch_mode=job_launch_mode,
        ),
    )