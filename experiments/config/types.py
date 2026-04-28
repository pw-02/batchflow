from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch


JobLaunchMode = Literal["process"]
DeploymentMode = Literal["local_embedded", "external_existing", "remote_managed"]


@dataclass
class BatchflowClientConfig:
    prefetch_batches: int = 2
    request_poll_interval_seconds: float = 0.05
    fetch_timeout_seconds: float = 30.0
    coordinator_timeout_seconds: float = 50.0
    queue_get_timeout_seconds: float = 0.5
    pin_memory: bool = True if torch.cuda.is_available() else False


@dataclass
class JobConfig:
    name: str = "job"

    dataset_name: str = ""
    dataset_version: str = "v1"
    dataset_uri: str = ""
    split: str = "train"
    region_name: str | None = None

    model_name: str = ""
    transform_name: str = ""

    batch_size: int = 128
    num_steps: int = 200
    warmup_steps: int = 10
    learning_rate: float = 1e-3
    seed: int = 123
    shuffle: bool = True
    drop_last: bool = False

    device: str = "auto"
    use_amp: bool | None = None

    simulated_processing_delay_ms: float = 0.0
    simulated_compute_time_s: float = 0.0

    batchflow_client: BatchflowClientConfig | None = None


@dataclass
class PytorchSystemConfig:
    name: str = "pytorch"
    num_workers: int = 0
    persistent_workers: bool = False