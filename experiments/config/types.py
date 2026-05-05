from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BatchFlowTorchClientConfig:
    coordinator_address: str = "127.0.0.1:50051"

    lookahead_batches: int = 16
    max_ready_batches: int = 4
    parallel_fetch_workers: int = 4

    request_poll_interval_seconds: float = 0.05
    fetch_timeout_seconds: float | None = 30.0
    coordinator_timeout_seconds: float | None = None
    ready_queue_timeout_seconds: float = 0.5

    pin_memory: bool = True
    finish_job_on_close: bool = True

    log_interval_seconds: float = 2.0
    log_every_n_batches: int = 20
    log_trainer_waits: bool = True
    log_pending_batch_every_n_polls: int = 50


@dataclass(frozen=True)
class PytorchSystemConfig:
    name: str = "pytorch"
    num_workers: int = 0
    persistent_workers: bool = False


@dataclass(frozen=True)
class BatchFlowJobDatasetConfig:
    dataset_id: str


@dataclass(frozen=True)
class PytorchJobDatasetConfig:
    dataset_name: str
    dataset_uri: str
    split: str
    transform_name: str
    batch_size: int
    shuffle: bool = True
    drop_last: bool = False


@dataclass(frozen=True)
class JobConfig:
    name: str
    model_name: str
    num_steps: int
    warmup_steps: int
    learning_rate: float
    seed: int

    batchflow: BatchFlowJobDatasetConfig
    pytorch: PytorchJobDatasetConfig

    device: str = "auto"
    use_amp: bool | None = None
    simulated_compute_time_s: float = 0.0