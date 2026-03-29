from __future__ import annotations

from dataclasses import dataclass

from experiments.common.config_types import (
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


@dataclass(frozen=True)
class SingleJobRunSpec:
    run_name: str
    system_name: str          # "pytorch" | "batchflow"
    workload: WorkloadConfig
    execution: ExecutionConfig
    system: object


def _base_workload(*, model_name: str, transform_name: str) -> WorkloadConfig:
    return WorkloadConfig(
        dataset_name="cifar10-s3",
        dataset_version="v1",
        dataset_uri="s3://sdl-cifar10",
        split="train",
        region_name="us-west-2",
        model_name=model_name,
        transform_name=transform_name,
        batch_size=128,
        num_steps=500,
        warmup_steps=10,
        learning_rate=1e-3,
        seed=123,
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
        workload = _base_workload(model_name=model_name, transform_name=transform_name)
        execution = _base_execution()

        for num_workers, persistent_workers in PYTORCH_WORKER_SWEEP:
            suffix = "_persist" if persistent_workers and num_workers > 0 else ""
            run_name = f"pytorch_{model_name}_nw{num_workers}{suffix}"

            runs.append(
                SingleJobRunSpec(
                    run_name=run_name,
                    system_name="pytorch",
                    workload=workload,
                    execution=execution,
                    system=PytorchSystemConfig(
                        num_workers=num_workers,
                        persistent_workers=persistent_workers,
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
        workload = _base_workload(model_name=model_name, transform_name=transform_name)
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
                        batchflow_worker_count=worker_count,
                        worker_launch_mode=worker_launch_mode,
                        scheduler_mode="planner_adaptive",
                    ),
                )
            )

    return tuple(runs)