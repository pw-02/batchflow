from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from experiments.config.types import (
    BatchflowSystemConfig,
    ExecutionConfig,
    PytorchSystemConfig,
    WorkloadConfig,
)
from experiments.common.workload_utils import (
    BATCHFLOW_WORKER_SWEEP,
    MODEL_NAMES,
    MODEL_TRANSFORM_MAP,
    PYTORCH_WORKER_SWEEP,
)


SystemConfig = Union[PytorchSystemConfig, BatchflowSystemConfig]


@dataclass(frozen=True)
class SingleJobRunSpec:
    run_name: str
    system_name: str          # "pytorch" | "batchflow"
    workload: WorkloadConfig
    execution: ExecutionConfig
    system: SystemConfig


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


def _base_execution() -> ExecutionConfig:
    return ExecutionConfig(
        device="auto",
        use_amp=None,
    )


def pytorch_single_job_single_machine_worker_sweep() -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []

    for model_name in MODEL_NAMES:
        transform_name = MODEL_TRANSFORM_MAP[model_name]
        workload = _base_workload(
            model_name=model_name,
            transform_name=transform_name,
        )
        execution = _base_execution()

        for num_workers in PYTORCH_WORKER_SWEEP:
            run_name = f"pytorch_{model_name}_nw{num_workers}"

            runs.append(
                SingleJobRunSpec(
                    run_name=run_name,
                    system_name="pytorch",
                    workload=workload,
                    execution=execution,
                    system=PytorchSystemConfig(
                        num_workers=num_workers,
                        persistent_workers=(num_workers > 0),
                    ),
                )
            )

    return tuple(runs)


def batchflow_single_job_single_machine_worker_sweep(
    *,
    worker_launch_mode: str = "thread",
) -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []

    for model_name in MODEL_NAMES:
        transform_name = MODEL_TRANSFORM_MAP[model_name]
        workload = _base_workload(
            model_name=model_name,
            transform_name=transform_name,
        )
        execution = _base_execution()

        for worker_count in BATCHFLOW_WORKER_SWEEP:
            run_name = f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}"

            runs.append(
                SingleJobRunSpec(
                    run_name=run_name,
                    system_name="batchflow",
                    workload=workload,
                    execution=execution,
                    system=BatchflowSystemConfig(
                        worker_count=worker_count,
                        worker_launch_mode=worker_launch_mode,
                        scheduler_mode="planner_adaptive",
                    ),
                )
            )

    return tuple(runs)


def resnet18_batchflow_v_pytorch_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []

    # dataset_name = "imagenet-s3"
    # dataset_uri = "s3://imagenet1k-sdl"
    split = "train"
    model_name = "resnet18"
    transform_name = MODEL_TRANSFORM_MAP[model_name]

    workload = _base_workload(
        model_name=model_name,
        transform_name=transform_name,
        # dataset_name=dataset_name,
        # dataset_uri=dataset_uri,
        split=split,
        num_steps=200,
    )
    execution = _base_execution()

    worker_sweep = [32]
    worker_launch_mode = "process"   # "thread" or "process"

    for worker_count in worker_sweep:
        batchflow_run_name = f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}"
        pytorch_run_name = f"pytorch_{model_name}_nw{worker_count}_{worker_launch_mode}"

        runs.append(
            SingleJobRunSpec(
                run_name=batchflow_run_name,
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
            )
        )

        runs.append(
            SingleJobRunSpec(
                run_name=pytorch_run_name,
                system_name="pytorch",
                workload=workload,
                execution=execution,
                system=PytorchSystemConfig(
                    num_workers=worker_count,
                    persistent_workers=(worker_count > 0),
                ),
            )
        )

    return tuple(runs)