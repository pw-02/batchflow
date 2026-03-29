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



@dataclass(frozen=True)
class BatchflowSystemConfig:
    scheduler_mode: str = "planner_adaptive"    # "fifo_static" | "planner_adaptive" | "trainer_feedback"

    batchflow_worker_count: int = 1
    worker_launch_mode: str = "thread"          # "thread" | "process"

    batchflow_lookahead_batches: int = 64
    batchflow_prefetch_batches: int = 32
    scheduler_ready_ahead_target: int = 32
    trainer_feedback_weight: float = 0.5

    batchflow_worker_fetch_ports_start: int = 60061
    batchflow_s3_threads: int = 2
    batchflow_decode_transform_threads: int = 2
    batchflow_worker_poll_interval_seconds: float = 0.02
    transient_storage_backend: str = "memory"

    planner_host: str = "127.0.0.1"
    planner_port: int = 50051
    

    @property
    def planner_addr(self) -> str:
        return f"{self.planner_host}:{self.planner_port}"
    
