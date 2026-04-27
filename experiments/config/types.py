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


@dataclass
class BatchflowSystemConfig:
    name: str = "batchflow"

    coordinator_grpc_max_workers: int = 8
    coordinator_lookahead_default: int = 64

    scheduler_mode: str = "coordinator_adaptive"
    scheduler_lookahead_candidate_window: int = 32
    scheduler_reusable_reuse_threshold: float = 1.0
    scheduler_reusable_cost_threshold: float = 8.0
    scheduler_ready_ahead_target: int = 16
    scheduling_trainer_feedback_weight: float = 0.5

    worker_count: int = 1
    worker_s3_fetch_threads: int = 4
    worker_decode_transform_threads: int = 4
    worker_poll_interval_seconds: float = 0.02
    worker_transient_storage_backend: str = "memory"


@dataclass
class CoordinatorEndpointConfig:
    host: str = "127.0.0.1"
    port: int = 50051

    @property
    def addr(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass
class WorkerNodeConfig:
    name: str = "worker-node"
    host: str = "127.0.0.1"

    worker_count: int = 1
    fetch_ports_start: int = 60061
    cache_root_dir: str = "worker_cache"

    launch_mode: Literal["local_process", "ssh", "slurm", "k8s", "external"] = "external"

    ssh_user: str | None = None
    ssh_port: int = 22
    ssh_key_path: str | None = None

    slurm_partition: str | None = None
    slurm_account: str | None = None
    slurm_time_limit: str | None = None

    k8s_namespace: str | None = None
    k8s_image: str | None = None

    extra_env: dict[str, str] = field(default_factory=dict)


@dataclass
class BatchflowDeploymentConfig:
    mode: DeploymentMode = "local_embedded"

    coordinator: CoordinatorEndpointConfig = field(default_factory=CoordinatorEndpointConfig)

    coordinator_launch_mode: Literal["local_process", "ssh", "slurm", "k8s", "external"] = "local_process"

    coordinator_work_dir: str = "coordinator_runtime"
    coordinator_log_dir: str = "coordinator_logs"

    remote_launcher: Literal["ssh", "slurm", "k8s"] = "ssh"

    worker_nodes: list[WorkerNodeConfig] = field(default_factory=list)

    startup_timeout_seconds: float = 30.0
    shutdown_timeout_seconds: float = 10.0
    verify_connectivity: bool = True