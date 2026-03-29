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

    shuffle: bool = True
    drop_last: bool = False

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
    persistent_workers: bool | None = None

    @property
    def to_dict(self) -> dict:
        return {
            "num_workers": self.num_workers,
            "persistent_workers": self.persistent_workers,
        }

@dataclass(frozen=True)
class BatchflowSystemConfig:
    # scheduler / planner
    scheduler_mode: str = "planner_adaptive"   # "fifo_static" | "planner_adaptive" | "trainer_feedback"
    lookahead_batches: int = 64
    prefetch_batches: int = 8
    scheduler_ready_ahead_target: int = 8
    trainer_feedback_weight: float = 0.5

    # planner endpoint
    planner_host: str = "127.0.0.1"
    planner_port: int = 50051

    # worker orchestration
    worker_count: int = 1
    worker_launch_mode: str = "process"        # "thread" | "process"
    worker_fetch_ports_start: int = 60061
    worker_poll_interval_seconds: float = 0.02

    # worker internals
    s3_threads: int = 4
    decode_transform_threads: int = 4
    transient_storage_backend: str = "memory"

    # dataset/client-side runtime knobs
    request_poll_interval_seconds: float = 0.05
    fetch_timeout_seconds: float = 30.0
    planner_timeout_seconds: float = 50.0
    queue_get_timeout_seconds: float = 0.5

    @property
    def planner_addr(self) -> str:
        return f"{self.planner_host}:{self.planner_port}"

    @property
    def to_dict(self) -> dict:
        return {
            "scheduler_mode": self.scheduler_mode,
            "lookahead_batches": self.lookahead_batches,
            "prefetch_batches": self.prefetch_batches,
            "scheduler_ready_ahead_target": self.scheduler_ready_ahead_target,
            "trainer_feedback_weight": self.trainer_feedback_weight,
            "planner_host": self.planner_host,
            "planner_port": self.planner_port,
            "worker_count": self.worker_count,
            "worker_launch_mode": self.worker_launch_mode,
            "worker_fetch_ports_start": self.worker_fetch_ports_start,
            "worker_poll_interval_seconds": self.worker_poll_interval_seconds,
            "s3_threads": self.s3_threads,
            "decode_transform_threads": self.decode_transform_threads,
            "transient_storage_backend": self.transient_storage_backend,
            "request_poll_interval_seconds": self.request_poll_interval_seconds,
            "fetch_timeout_seconds": self.fetch_timeout_seconds,
            "planner_timeout_seconds": self.planner_timeout_seconds,
            "queue_get_timeout_seconds": self.queue_get_timeout_seconds,
        }


@dataclass(frozen=True)
class BatchflowDatasetRuntimeConfig:
    """
    Per-run state, not static system config.
    """
    job_id: str = ""
    epoch: int = 0
    rank: int = 0
    world_size: int = 1

    @property
    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "epoch": self.epoch,
            "rank": self.rank,
            "world_size": self.world_size,
        }