from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class WorkloadConfig:
    dataset_name: str
    dataset_version: str
    dataset_uri: str
    split: str
    region_name: str | None

    model_name: str
    transform_name: str
    batch_size: int
    num_steps: int
    warmup_steps: int
    learning_rate: float
    seed: int

    shuffle: bool = True
    drop_last: bool = False
    simulated_processing_delay_ms: float = 0.0

    @property
    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "dataset_version": self.dataset_version,
            "dataset_uri": self.dataset_uri,
            "split": self.split,
            "region_name": self.region_name,
            "model_name": self.model_name,
            "transform_name": self.transform_name,
            "batch_size": self.batch_size,
            "num_steps": self.num_steps,
            "warmup_steps": self.warmup_steps,
            "learning_rate": self.learning_rate,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "drop_last": self.drop_last,
            "simulated_processing_delay_ms": self.simulated_processing_delay_ms,
        }


@dataclass(frozen=True)
class ExecutionConfig:
    device: str = "auto"
    use_amp: bool | None = None
    results_dir: Path = Path("results")

    @property
    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "use_amp": self.use_amp,
            "results_dir": str(self.results_dir),
        }


@dataclass(frozen=True)
class PytorchSystemConfig:
    num_workers: int = 0
    persistent_workers: bool | None = None

    @property
    def to_dict(self) -> dict:
        return {
            "num_workers": self.num_workers,
            "persistent_workers": self.persistent_workers,
        }


@dataclass(frozen=True)
class BatchflowSystemConfig:
    
    planner_host: str = "127.0.0.1"
    planner_port: int = 50051
    planner_grpc_max_workers: int = 8
    planner_lookahead_default: int = 64

    # Scheduler parameters
    scheduler_mode: str = "planner_adaptive"
    scheduler_lookahead_candidate_window: int = 64
    scheduler_reusable_reuse_threshold: float = 1.0
    scheduler_reusable_cost_threshold: float = 8.0
    scheduler_ready_ahead_target: int = 8
    scheduling_trainer_feedback_weight: float = 0.5

    # Torch Dataset parameters
    torch_dataset_prefetch_batches: int = 8
    torch_dataset_request_poll_interval_seconds: float = 0.05
    torch_dataset_fetch_timeout_seconds: float = 30.0
    torch_dataset_planner_timeout_seconds: float = 50.0
    torch_dataset_queue_get_timeout_seconds: float = 0.5
    torch_dataset_pin_memory: bool = True if torch.cuda.is_available() else False



    #worker parameters
    worker_count: int = 1
    worker_launch_mode: str = "process"
    worker_fetch_ports_start: int = 60061
    worker_poll_interval_seconds: float = 0.02

    worker_s3_fetch_threads: int = 4
    worker_decode_transform_threads: int = 4
    worker_transient_storage_backend: str = "memory"
    worker_cache_root_dir: Path = Path("worker_cache")

    @property
    def planner_addr(self) -> str:
        return f"{self.planner_host}:{self.planner_port}"

    @property
    def to_dict(self) -> dict:
        return {
            "planner_grpc_max_workers": self.planner_grpc_max_workers,
            "planner_lookahead_default": self.planner_lookahead_default,
            "scheduler_mode": self.scheduler_mode,
            "scheduler_lookahead_candidate_window": self.scheduler_lookahead_candidate_window,
            "scheduler_reusable_reuse_threshold": self.scheduler_reusable_reuse_threshold,
            "scheduler_reusable_cost_threshold": self.scheduler_reusable_cost_threshold,
            "scheduler_ready_ahead_target": self.scheduler_ready_ahead_target,
            "scheduling_trainer_feedback_weight": self.scheduling_trainer_feedback_weight,
            "torch_dataset_prefetch_batches": self.torch_dataset_prefetch_batches,
            "torch_dataset_request_poll_interval_seconds": self.torch_dataset_request_poll_interval_seconds,
            "torch_dataset_fetch_timeout_seconds": self.torch_dataset_fetch_timeout_seconds,
            "torch_dataset_planner_timeout_seconds": self.torch_dataset_planner_timeout_seconds,
            "torch_dataset_queue_get_timeout_seconds": self.torch_dataset_queue_get_timeout_seconds,
            "torch_dataset_pin_memory": self.torch_dataset_pin_memory,
            "planner_host": self.planner_host,
            "planner_port": self.planner_port,
            "worker_count": self.worker_count,
            "worker_launch_mode": self.worker_launch_mode,
            "worker_fetch_ports_start": self.worker_fetch_ports_start,
            "worker_poll_interval_seconds": self.worker_poll_interval_seconds,
            "worker_s3_fetch_threads": self.worker_s3_fetch_threads,
            "worker_decode_transform_threads": self.worker_decode_transform_threads,
            "worker_transient_storage_backend": self.worker_transient_storage_backend,
            "worker_cache_root_dir": str(self.worker_cache_root_dir),
        }