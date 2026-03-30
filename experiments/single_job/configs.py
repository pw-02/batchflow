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

DEFAULT_EXPERIMENT_NAME = "benchmark_single_job"
DEFAULT_RESULTS_ROOT = Path("results")


@dataclass(frozen=True)
class SingleJobRunSpec:
    run_name: str
    system_name: SystemName
    workload: WorkloadConfig
    execution: ExecutionConfig
    system: SystemConfig
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    experiment_config_name: str = "default"
    results_root: Path = DEFAULT_RESULTS_ROOT


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def make_execution(*, device: str | None = None) -> ExecutionConfig:
    return ExecutionConfig(
        device=device or default_device(),
        use_amp=None,
        results_dir=DEFAULT_RESULTS_ROOT,
    )


def make_workload(
    *,
    model_name: str,
    dataset_name: str = "cifar10-s3",
    dataset_uri: str = "s3://sdl-cifar10",
    split: str = "train",
    num_steps: int = 500,
    batch_size: int = 128,
) -> WorkloadConfig:
    return WorkloadConfig(
        dataset_name=dataset_name,
        dataset_version="v1",
        dataset_uri=dataset_uri,
        split=split,
        region_name="us-west-2",
        model_name=model_name,
        transform_name=MODEL_TRANSFORM_MAP[model_name],
        batch_size=batch_size,
        num_steps=num_steps,
        warmup_steps=10,
        learning_rate=1e-3,
        seed=123,
        shuffle=True,
        drop_last=False,
    )


def make_spec(
    *,
    run_name: str,
    system_name: SystemName,
    workload: WorkloadConfig,
    system: SystemConfig,
    execution: ExecutionConfig | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT_NAME,
    experiment_config_name: str = "default",
) -> SingleJobRunSpec:
    return SingleJobRunSpec(
        run_name=run_name,
        system_name=system_name,
        workload=workload,
        execution=execution or make_execution(),
        system=system,
        experiment_name=experiment_name,
        experiment_config_name=experiment_config_name,
        results_root=DEFAULT_RESULTS_ROOT,
    )


def batchflow_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    workload = make_workload(
        model_name="resnet18",
        num_steps=15,
    )

    return (
        make_spec(
            run_name="batchflow_resnet18",
            system_name="batchflow",
            workload=workload,
            system=BatchflowSystemConfig(
                worker_count=1,
            ),
            experiment_config_name="batchflow_single_machine",
        ),
    )


def pytorch_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    workload = make_workload(
        model_name="resnet18",
        num_steps=15,
    )

    return (
        make_spec(
            run_name="pytorch_resnet18",
            system_name="pytorch",
            workload=workload,
            system=PytorchSystemConfig(
                num_workers=1,
                persistent_workers=False,
            ),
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
        workload = make_workload(model_name=model_name)
        for worker_count in worker_counts:
            runs.append(
                make_spec(
                    run_name=f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}",
                    system_name="batchflow",
                    workload=workload,
                    system=BatchflowSystemConfig(
                        worker_count=worker_count,
                        worker_launch_mode=worker_launch_mode,
                    ),
                    experiment_config_name="batchflow_worker_sweep",
                )
            )
    return tuple(runs)


def resnet18_batchflow_v_pytorch_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []
    model_name = "resnet18"
    workload = make_workload(model_name=model_name,split="train",num_steps=200,)

    worker_counts = (32,)
    worker_launch_mode = "process"
    experiment_config_name = "resnet18_batchflow_vs_pytorch"
    for worker_count in worker_counts:
        runs.append(
            make_spec(
                run_name=f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}",
                system_name="batchflow",
                workload=workload,
                system=BatchflowSystemConfig(
                    worker_count=worker_count,
                    worker_launch_mode=worker_launch_mode,
                ),
                experiment_config_name=experiment_config_name,
            )
        )

        runs.append(
            make_spec(
                run_name=f"pytorch_{model_name}_nw{worker_count}",
                system_name="pytorch",
                workload=workload,
                system=PytorchSystemConfig(
                    num_workers=worker_count,
                    persistent_workers=(worker_count > 0),
                ),
                experiment_config_name=experiment_config_name,
            )
        )

    return tuple(runs)