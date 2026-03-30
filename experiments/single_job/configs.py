from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path
from typing import Iterable, Literal, Union

import torch

from experiments.common.workload_utils import CEILING_MODEL_NAMES, MODEL_TRANSFORM_MAP
from experiments.common.config_types import (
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
    warmup_steps: int = 10,
    learning_rate: float = 1e-3,
    seed: int = 123,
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
        warmup_steps=warmup_steps,
        learning_rate=learning_rate,
        seed=seed,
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
                batchflow_worker_count=1,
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

    for model_name in CEILING_MODEL_NAMES:
        workload = make_workload(model_name=model_name)
        for worker_count in worker_counts:
            runs.append(
                make_spec(
                    run_name=f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}",
                    system_name="batchflow",
                    workload=workload,
                    system=BatchflowSystemConfig(
                        batchflow_worker_count=worker_count,
                        worker_launch_mode=worker_launch_mode,
                    ),
                    experiment_config_name="batchflow_worker_sweep",
                )
            )
    return tuple(runs)


def resnet18_batchflow_v_pytorch_single_job_single_machine() -> tuple[SingleJobRunSpec, ...]:
    runs: list[SingleJobRunSpec] = []
    model_name = "resnet18"
    workload = make_workload(
        model_name=model_name,
        split="train",
        num_steps=200,
    )

    worker_counts = (32,)
    worker_launch_mode = "process"
    experiment_config_name = "resnet18_batchflow_vs_pytorch"

    for worker_count in worker_counts:
        # Uncomment if you want PyTorch in this comparison too.
        # runs.append(
        #     make_spec(
        #         run_name=f"pytorch_{model_name}_nw{worker_count}",
        #         system_name="pytorch",
        #         workload=workload,
        #         system=PytorchSystemConfig(
        #             num_workers=worker_count,
        #             persistent_workers=(worker_count > 0),
        #         ),
        #         experiment_config_name=experiment_config_name,
        #     )
        # )

        runs.append(
            make_spec(
                run_name=f"batchflow_{model_name}_w{worker_count}_{worker_launch_mode}",
                system_name="batchflow",
                workload=workload,
                system=BatchflowSystemConfig(
                    batchflow_worker_count=worker_count,
                    worker_launch_mode=worker_launch_mode,
                    scheduler_ready_ahead_target=worker_count,
                ),
                experiment_config_name=experiment_config_name,
            )
        )

    return tuple(runs)


def _short_bool(value: bool) -> str:
    return "on" if value else "off"


def _batchflow_run_name(
    *,
    model_name: str,
    cfg: BatchflowSystemConfig,
) -> str:
    return (
        f"batchflow_{model_name}"
        f"_wc{cfg.batchflow_worker_count}"
        f"_{cfg.worker_launch_mode}"
        f"_pf{cfg.batchflow_prefetch_batches}"
        f"_s3t{cfg.batchflow_s3_threads}"
        f"_dect{cfg.batchflow_decode_transform_threads}"
        f"_look{cfg.batchflow_lookahead_batches}"
        f"_ready{cfg.scheduler_ready_ahead_target}"
    )


def _batchflow_config_grid(
    *,
    base: BatchflowSystemConfig,
    worker_counts: Iterable[int] = (1,),
    worker_launch_modes: Iterable[str] = ("process",),
    prefetch_batches: Iterable[int] = (2,),
    s3_fetch_threads: Iterable[int] = (4,),
    decode_transform_threads: Iterable[int] = (4,),
    planner_lookahead_batches: Iterable[int] = (64,),
    scheduler_ready_ahead_targets: Iterable[int] = (16,),
    scheduler_modes: Iterable[str] = ("planner_adaptive",),
) -> tuple[BatchflowSystemConfig, ...]:
    configs: list[BatchflowSystemConfig] = []

    for (
        worker_count,
        worker_launch_mode,
        batchflow_prefetch_batches,
        batchflow_s3_threads,
        batchflow_decode_transform_threads,
        batchflow_lookahead_batches,
        scheduler_ready_ahead_target,
        scheduler_mode,
    ) in product(
        worker_counts,
        worker_launch_modes,
        prefetch_batches,
        s3_fetch_threads,
        decode_transform_threads,
        planner_lookahead_batches,
        scheduler_ready_ahead_targets,
        scheduler_modes,
    ):
        cfg = replace(
            base,
            batchflow_worker_count=worker_count,
            worker_launch_mode=worker_launch_mode,
            batchflow_prefetch_batches=batchflow_prefetch_batches,
            batchflow_s3_threads=batchflow_s3_threads,
            batchflow_decode_transform_threads=batchflow_decode_transform_threads,
            batchflow_lookahead_batches=batchflow_lookahead_batches,
            scheduler_ready_ahead_target=scheduler_ready_ahead_target,
            scheduler_mode=scheduler_mode,
        )
        configs.append(cfg)

    return tuple(configs)


def batchflow_config_sweep_resnet18() -> tuple[SingleJobRunSpec, ...]:
    workload = make_workload(
        model_name="resnet18",
        split="train",
        num_steps=200,
    )

    base = BatchflowSystemConfig(
        scheduler_mode="planner_adaptive",
        trainer_feedback_weight=0.5,
        batchflow_lookahead_batches=64,
        batchflow_prefetch_batches=2,
        scheduler_ready_ahead_target=16,
        batchflow_worker_count=1,
        worker_launch_mode="process",
        batchflow_s3_threads=4,
        batchflow_decode_transform_threads=4,
    )

    configs = _batchflow_config_grid(
        base=base,
        worker_counts=(32,),
        worker_launch_modes=("process",),
        prefetch_batches=(2, 4, 8),
        s3_fetch_threads=(2, 4),
        decode_transform_threads=(2, 4),
        planner_lookahead_batches=(32, 64, 128),
        scheduler_ready_ahead_targets=(8, 16, 32),
        scheduler_modes=("planner_adaptive",),
    )
    print(f"Generated {len(configs)} BatchFlow system configs for resnet18 sweep")

    runs: list[SingleJobRunSpec] = []
    for cfg in configs:
        runs.append(
            make_spec(
                run_name=_batchflow_run_name(
                    model_name=workload.model_name,
                    cfg=cfg,
                ),
                system_name="batchflow",
                workload=workload,
                system=cfg,
                experiment_config_name="batchflow_config_sweep_resnet18",
            )
        )

    return tuple(runs)