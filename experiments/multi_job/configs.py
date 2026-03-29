from __future__ import annotations

from dataclasses import dataclass

from experiments.common.config_types import (
    ExecutionConfig,
    PytorchSystemConfig,
    BatchflowSystemConfig,
    WorkloadConfig,
)

from experiments.common.workload_utils import MODEL_TRANSFORM_MAP

@dataclass(frozen=True)
class MultiJobRunSpec:
    run_name: str
    system_name: str          # "batchflow"
    workloads: tuple[WorkloadConfig, ...]
    execution: ExecutionConfig
    system: object


def _workload(
    *,
    model_name: str,
    transform_name: str,
    batch_size: int,
    num_steps: int,
    warmup_steps: int,
    learning_rate: float,
    seed: int,
) -> WorkloadConfig:
    return WorkloadConfig(
        dataset_name="cifar10-s3",
        dataset_version="v1",
        dataset_uri="s3://sdl-cifar10",
        split="train",
        region_name="us-west-2",
        model_name=model_name,
        transform_name=transform_name,
        batch_size=batch_size,
        num_steps=num_steps,
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        seed=seed,
    )


def batchflow_multi_job_fast_slow_pair(
    *,
    worker_launch_mode: str = "thread",
    scheduler_mode: str = "planner_adaptive",
) -> tuple[MultiJobRunSpec, ...]:
    execution = ExecutionConfig(
        device="auto",
        use_amp=None,
    )

    # Same dataset, different models / workloads.
    # You can later vary transform or batch size too.
    workloads = (
        _workload(
            model_name="resnet18",
            transform_name=MODEL_TRANSFORM_MAP["resnet18"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=123,
        ),
        _workload(
            model_name="resnet50",
            transform_name=MODEL_TRANSFORM_MAP["resnet50"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=456,
        ),
    )

    return (
        MultiJobRunSpec(
            run_name=f"batchflow_multi_job_pair_{scheduler_mode}_{worker_launch_mode}",
            system_name="batchflow",
            workloads=workloads,
            execution=execution,
            system=BatchflowSystemConfig(
                scheduler_mode=scheduler_mode,
                trainer_feedback_weight=100.0,
                batchflow_worker_count=4,
                worker_launch_mode=worker_launch_mode,
            ),
        ),
    )


def batchflow_multi_job_mixed_models_sweep(
    *,
    worker_launch_mode: str = "thread",
) -> tuple[MultiJobRunSpec, ...]:
    execution = ExecutionConfig(
        device="auto",
        use_amp=None,
    )

    workloads = (
        _workload(
            model_name="resnet18",
            transform_name=MODEL_TRANSFORM_MAP["resnet18"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=123,
        ),
        _workload(
            model_name="mobilenet_v3_small",
            transform_name=MODEL_TRANSFORM_MAP["mobilenet_v3_small"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=456,
        ),
        _workload(
            model_name="resnet50",
            transform_name=MODEL_TRANSFORM_MAP["resnet50"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=789,
        ),
    )

    specs: list[MultiJobRunSpec] = []
    for scheduler_mode in ("fifo_static", "planner_adaptive", "trainer_feedback"):
        for worker_count in (2, 4, 8):
            specs.append(
                MultiJobRunSpec(
                    run_name=f"batchflow_multi_job_mixed_{scheduler_mode}_w{worker_count}_{worker_launch_mode}",
                    system_name="batchflow",
                    workloads=workloads,
                    execution=execution,
                    system=BatchflowSystemConfig(
                        scheduler_mode=scheduler_mode,
                        trainer_feedback_weight=100.0,
                        batchflow_worker_count=worker_count,
                        worker_launch_mode=worker_launch_mode,
                    ),
                )
            )

    return tuple(specs)


def pytorch_multi_job_fast_slow_pair() -> tuple[MultiJobRunSpec, ...]:
    execution = ExecutionConfig(
        device="auto",
        use_amp=None,
    )

    workloads = (
        _workload(
            model_name="resnet18",
            transform_name=MODEL_TRANSFORM_MAP["resnet18"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=123,
        ),
        _workload(
            model_name="resnet50",
            transform_name=MODEL_TRANSFORM_MAP["resnet50"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=456,
        ),
    )

    specs: list[MultiJobRunSpec] = []
    for num_workers, persistent_workers in (
        (0, False),
        (2, False),
        (2, True),
        (4, False),
        (4, True),
        (8, False),
        (8, True),
    ):
        suffix = "_persist" if persistent_workers and num_workers > 0 else ""
        specs.append(
            MultiJobRunSpec(
                run_name=f"pytorch_multi_job_pair_nw{num_workers}{suffix}",
                system_name="pytorch",
                workloads=workloads,
                execution=execution,
                system=PytorchSystemConfig(
                    num_workers=num_workers,
                    persistent_workers=persistent_workers,
                ),
            )
        )

    return tuple(specs)


def pytorch_multi_job_mixed_models_sweep() -> tuple[MultiJobRunSpec, ...]:
    execution = ExecutionConfig(
        device="auto",
        use_amp=None,
    )

    workloads = (
        _workload(
            model_name="resnet18",
            transform_name=MODEL_TRANSFORM_MAP["resnet18"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=123,
        ),
        _workload(
            model_name="mobilenet_v3_small",
            transform_name=MODEL_TRANSFORM_MAP["mobilenet_v3_small"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=456,
        ),
        _workload(
            model_name="resnet50",
            transform_name=MODEL_TRANSFORM_MAP["resnet50"],
            batch_size=128,
            num_steps=200,
            warmup_steps=10,
            learning_rate=1e-3,
            seed=789,
        ),
    )

    specs: list[MultiJobRunSpec] = []
    for num_workers, persistent_workers in (
        (0, False),
        (2, False),
        (2, True),
        (4, False),
        (4, True),
        (8, False),
        (8, True),
    ):
        suffix = "_persist" if persistent_workers and num_workers > 0 else ""
        specs.append(
            MultiJobRunSpec(
                run_name=f"pytorch_multi_job_mixed_nw{num_workers}{suffix}",
                system_name="pytorch",
                workloads=workloads,
                execution=execution,
                system=PytorchSystemConfig(
                    num_workers=num_workers,
                    persistent_workers=persistent_workers,
                ),
            )
        )

    return tuple(specs)