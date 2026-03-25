from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class ExperimentConfig:
    # Dataset
    dataset_name: str
    dataset_uri: str
    dataset_version: str = "v1"
    split: str = "train"
    region_name: str | None = None

    # Training
    batch_size: int = 4
    num_steps: int = 100
    warmup_steps: int = 5
    learning_rate: float = 1e-3
    seed: int = 123

    # Shared transform config
    transform_name: str = "resize_224"
    simulated_processing_delay_ms: float = 0.0

    # PyTorch sweep
    pytorch_num_workers_options: List[int] = field(default_factory=lambda: [0, 2, 4])
    pytorch_use_persistent_workers: bool = True

    # BatchFlow sweep
    batchflow_worker_count_options: List[int] = field(default_factory=lambda: [1, 2])
    batchflow_lookahead_batches: int = 16
    batchflow_prefetch_batches: int = 4
    selected_systems: list[str] = field(
        default_factory=lambda: ["pytorch", "batchflow"]
    )
    # Runtime
    planner_addr: str = "127.0.0.1:50051"

    # Output
    results_dir: Path = Path("results")
    tmp_dir: Path = Path("tmp")


def batchflow_only_experiment(batchflow_worker_count_options: List[int] = [1]) -> ExperimentConfig:
    return ExperimentConfig(
        dataset_name="cifar10-s3",
        dataset_uri="s3://sdl-cifar10",
        dataset_version="v1",
        split="train",
        region_name="us-west-2",
        batch_size=16,
        num_steps=25,
        warmup_steps=5,
        learning_rate=1e-3,
        seed=123,
        transform_name="imagenet_train", #resize_224_uint8, resize_224
        simulated_processing_delay_ms=0.0,
        pytorch_num_workers_options=[],
        batchflow_worker_count_options=batchflow_worker_count_options,
        batchflow_lookahead_batches=16,
        batchflow_prefetch_batches=4,
        selected_systems=["batchflow"],
     )

def default_experiment() -> ExperimentConfig:
    return ExperimentConfig(
        dataset_name="cifar10-s3",
        dataset_uri="s3://sdl-cifar10",
        dataset_version="v1",
        split="train",
        region_name="us-west-2",
        batch_size=16,
        num_steps=25,
        warmup_steps=5,
        learning_rate=1e-3,
        seed=123,
        transform_name="imagenet_train",
        simulated_processing_delay_ms=0.0,
        pytorch_num_workers_options=[0],
        batchflow_worker_count_options=[1],
        batchflow_lookahead_batches=32,
        batchflow_prefetch_batches=16,
        selected_systems=["pytorch", "batchflow"],
    )


def high_parallelism_experiment() -> ExperimentConfig:
    return ExperimentConfig(
        dataset_name="cifar10-s3",
        dataset_uri="s3://sdl-cifar10",
        dataset_version="v1",
        split="train",
        region_name="us-west-2",
        batch_size=8,
        num_steps=100,
        warmup_steps=5,
        learning_rate=1e-3,
        seed=123,
        transform_name="resize_224",
        simulated_processing_delay_ms=0.0,
        pytorch_num_workers_options=[2, 4, 8],
        batchflow_worker_count_options=[2, 4],
        batchflow_lookahead_batches=16,
        batchflow_prefetch_batches=8,
        selected_systems=["pytorch", "batchflow"],
    )


def expensive_preprocessing_experiment() -> ExperimentConfig:
    return ExperimentConfig(
        dataset_name="cifar10-s3",
        dataset_uri="s3://sdl-cifar10",
        dataset_version="v1",
        split="train",
        region_name="us-west-2",
        batch_size=4,
        num_steps=100,
        warmup_steps=5,
        learning_rate=1e-3,
        seed=123,
        transform_name="resize_224",
        simulated_processing_delay_ms=10.0,
        pytorch_num_workers_options=[0, 2, 4],
        batchflow_worker_count_options=[1, 2],
        batchflow_lookahead_batches=16,
        batchflow_prefetch_batches=4,
        selected_systems=["pytorch", "batchflow"],
    )


def experiment_registry() -> dict[str, ExperimentConfig]:
    return {
        # "default": default_experiment(),
        "batchflow_only": batchflow_only_experiment(batchflow_worker_count_options=[4]),
        # "high_parallel": high_parallelism_experiment(),
        # "expensive": expensive_preprocessing_experiment(),
        
    }