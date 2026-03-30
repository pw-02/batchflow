from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union

import torch

from experiments.common.workload_utils import MODEL_NAMES, MODEL_TRANSFORM_MAP
from experiments.config.types import (
    BatchflowSystemConfig,
    ExecutionConfig,
    PytorchSystemConfig,
    WorkloadConfig,
)

SystemConfig = Union[PytorchSystemConfig, BatchflowSystemConfig]
SystemName = Literal["pytorch", "batchflow"]


@dataclass(frozen=True)
class SingleJobRunSpec:
    run_name: str
    system_name: SystemName
    workload: WorkloadConfig
    execution: ExecutionConfig
    system: SystemConfig
    experiment_name: str = "benchmark_single_job"
    experiment_config_name: str = "default"
    results_root: Path = Path("results")


def _base_workload(
    *,
    model_name: str,
    transform_name: str,
    dataset_name: str = "cifar10-s3",
    dataset_uri: str = "s3://sdl-cifar10",
    split: str = "train",
    num_steps: int = 500,
) -> WorkloadConfig:
    return WorkloadConfig(
        dataset_name=dataset_name,
        dataset_version="v1",
        dataset_uri=dataset_uri,
        split=split,
        region_name="us-west-2",
        model_name=model_name,
        transform_name=transform_name,
        batch_size=128,
        num_steps=num_steps,
        warmup_steps=10,
        learning_rate=1e-3,
        seed=123,
        shuffle=True,
        drop_last=False,
    )

def _base_execution(*, device: str = "auto") -> ExecutionConfig:
    return ExecutionConfig(
        device=device,
        use_amp=None,
        results_dir=Path("results"),
    )

def _make_spec(
    *,
    run_name: str,
    system_name: SystemName,
    workload: WorkloadConfig,
    execution: ExecutionConfig,
    system: SystemConfig,
    experiment_name: str = "benchmark_single_job",
    experiment_config_name: str = "default",
    results_root: Path = Path("results"),
) -> SingleJobRunSpec:
    return SingleJobRunSpec(
        run_name=run_name,
        system_name=system_name,
        workload=workload,
        execution=execution,
        system=system,
        experiment_name=experiment_name,
        experiment_config_name=experiment_config_name,
        results_root=results_root,
    )


def batchflow_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    workload = _base_workload(
        model_name="resnet18",
        transform_name="imagenet_train",
        num_steps=15,
    )
    execution = _base_execution(device="cuda") if torch.cuda.is_available() else _base_execution(device="cpu")

    return (
        _make_spec(
            run_name="batchflow_resnet18",
            system_name="batchflow",
            workload=workload,
            execution=execution,
            system=BatchflowSystemConfig(
                worker_count=1,
            ),
            experiment_name="benchmark_single_job",
            experiment_config_name="batchflow_single_machine",
        ),
    )

def pytorch_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    workload = _base_workload(
        model_name="resnet18",
        transform_name="imagenet_train",
        num_steps=15,
    )
    execution = _base_execution(device="cuda") if torch.cuda.is_available() else _base_execution(device="cpu")

    return (
        _make_spec(
            run_name="pytorch_resnet18",
            system_name="pytorch",
            workload=workload,
            execution=execution,
            system=PytorchSystemConfig(
                num_workers=1,
                persistent_workers=False,
            ),
            experiment_name="benchmark_single_job",
            experiment_config_name="pytorch_single_machine",
        ),
    )


def batchflow_single_job_single_machine_worker_sweep(
    *,
    worker_launch_mode: str = "thread",
    worker_counts: tuple[int, ...] = (1,),
) -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []

    for model_name in MODEL_NAMES:
        transform_name = MODEL_TRANSFORM_MAP[model_name]
        workload = _base_workload(
            model_name=model_name,
            transform_name=transform_name,
        )
        execution = _base_execution(device="cuda") if torch.cuda.is_available() else _base_execution(device="cpu")

        for worker_count in worker_counts:
            runs.append(
                _make_spec(
                    run_name=f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}",
                    system_name="batchflow",
                    workload=workload,
                    execution=execution,
                    system=BatchflowSystemConfig(
                        worker_count=worker_count,
                        worker_launch_mode=worker_launch_mode,
                        scheduler_mode="planner_adaptive",
                    ),
                    experiment_name="benchmark_single_job",
                    experiment_config_name="batchflow_worker_sweep",
                )
            )

    return tuple(runs)


def resnet18_batchflow_v_pytorch_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []

    model_name = "resnet18"
    transform_name = MODEL_TRANSFORM_MAP[model_name]

    workload = _base_workload(
        model_name=model_name,
        transform_name=transform_name,
        split="train",
        num_steps=200,
    )
    execution = _base_execution(device="cuda") if torch.cuda.is_available() else _base_execution(device="cpu"       )

    worker_counts = (32,)
    worker_launch_mode = "process"

    for worker_count in worker_counts:
        runs.append(
            _make_spec(
                run_name=f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}",
                system_name="batchflow",
                workload=workload,
                execution=execution,
                system=BatchflowSystemConfig(
                    worker_count=worker_count,
                    worker_launch_mode=worker_launch_mode,
                    scheduler_mode="planner_adaptive",
                    lookahead_batches=64,
                    prefetch_batches=2,
                    scheduler_ready_ahead_target=16,
                    s3_threads=2,
                    decode_transform_threads=2,
                ),
                experiment_name="benchmark_single_job",
                experiment_config_name="resnet18_batchflow_vs_pytorch",
            )
        )

        runs.append(
            _make_spec(
                run_name=f"pytorch_{model_name}_nw{worker_count}",
                system_name="pytorch",
                workload=workload,
                execution=execution,
                system=PytorchSystemConfig(
                    num_workers=worker_count,
                    persistent_workers=(worker_count > 0),
                ),
                experiment_name="benchmark_single_job",
                experiment_config_name="resnet18_batchflow_vs_pytorch",
            )
        )

    return tuple(runs)