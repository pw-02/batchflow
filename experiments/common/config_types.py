from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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

    simulated_processing_delay_ms: float = 0.0


@dataclass(frozen=True)
class ExecutionConfig:
    device: str = "auto"          # "auto" | "cpu" | "cuda" | "cuda:0"
    use_amp: bool | None = None   # None => auto-enable on CUDA
    results_dir: Path = Path("results")
    tmp_dir: Path = Path("tmp")


@dataclass(frozen=True)
class PytorchSystemConfig:
    num_workers: int = 0
    @property
    def to_dict(self) -> dict:
        return {
            "num_workers": self.num_workers,
        }



@dataclass(frozen=True)
class BatchflowSystemConfig:
    scheduler_mode: str = "planner_adaptive"    # "fifo_static" | "planner_adaptive" | "trainer_feedback"

    batchflow_worker_count: int = 1
    worker_launch_mode: str = "process"          # "thread" | "process"

    batchflow_lookahead_batches: int = 64
    batchflow_prefetch_batches: int = 8
    scheduler_ready_ahead_target: int = 8
    trainer_feedback_weight: float = 0.5

    batchflow_worker_fetch_ports_start: int = 60061
    batchflow_s3_threads: int = 4
    batchflow_decode_transform_threads: int = 4
    batchflow_worker_poll_interval_seconds: float = 0.02
    transient_storage_backend: str = "memory"

    planner_host: str = "127.0.0.1"
    planner_port: int = 50051
    

    @property
    def planner_addr(self) -> str:
        return f"{self.planner_host}:{self.planner_port}"
    @property
    def to_dict(self) -> dict:
        return {
            "scheduler_mode": self.scheduler_mode,
            "batchflow_worker_count": self.batchflow_worker_count,
            "worker_launch_mode": self.worker_launch_mode,
            "batchflow_lookahead_batches": self.batchflow_lookahead_batches,
            "batchflow_prefetch_batches": self.batchflow_prefetch_batches,
            "scheduler_ready_ahead_target": self.scheduler_ready_ahead_target,
            "trainer_feedback_weight": self.trainer_feedback_weight,
            "batchflow_worker_fetch_ports_start": self.batchflow_worker_fetch_ports_start,
            "batchflow_s3_threads": self.batchflow_s3_threads,
            "batchflow_decode_transform_threads": self.batchflow_decode_transform_threads,
            "batchflow_worker_poll_interval_seconds": self.batchflow_worker_poll_interval_seconds,
            "transient_storage_backend": self.transient_storage_backend,
            "planner_host": self.planner_host,
            "planner_port": self.planner_port,
        }
    
