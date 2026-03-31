from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch


SystemName = Literal["pytorch", "batchflow"]
JobLaunchMode = Literal["process"]

DeploymentMode = Literal[
    "local_embedded",      # planner + workers launched by experiment runner locally
    "external_existing",   # planner/workers already running elsewhere
    "remote_managed",      # experiment runner launches remote planner/workers
]

RemoteLauncherType = Literal[
    "ssh",
    "slurm",
    "k8s",
]


@dataclass
class BatchflowClientConfig:
    prefetch_batches: int = 2
    request_poll_interval_seconds: float = 0.05
    fetch_timeout_seconds: float = 30.0
    planner_timeout_seconds: float = 50.0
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

    @property
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "num_workers": self.num_workers,
            "persistent_workers": self.persistent_workers,
        }


@dataclass
class BatchflowSystemConfig:
    name: str = "batchflow"

    planner_grpc_max_workers: int = 8
    planner_lookahead_default: int = 64

    scheduler_mode: str = "planner_adaptive"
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

    @property
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "planner_grpc_max_workers": self.planner_grpc_max_workers,
            "planner_lookahead_default": self.planner_lookahead_default,
            "scheduler_mode": self.scheduler_mode,
            "scheduler_lookahead_candidate_window": self.scheduler_lookahead_candidate_window,
            "scheduler_reusable_reuse_threshold": self.scheduler_reusable_reuse_threshold,
            "scheduler_reusable_cost_threshold": self.scheduler_reusable_cost_threshold,
            "scheduler_ready_ahead_target": self.scheduler_ready_ahead_target,
            "scheduling_trainer_feedback_weight": self.scheduling_trainer_feedback_weight,
            "worker_count": self.worker_count,
            "worker_s3_fetch_threads": self.worker_s3_fetch_threads,
            "worker_decode_transform_threads": self.worker_decode_transform_threads,
            "worker_poll_interval_seconds": self.worker_poll_interval_seconds,
            "worker_transient_storage_backend": self.worker_transient_storage_backend,
        }


@dataclass
class PlannerEndpointConfig:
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

    planner: PlannerEndpointConfig = field(default_factory=PlannerEndpointConfig)

    planner_launch_mode: Literal["local_process", "ssh", "slurm", "k8s", "external"] = "local_process"

    planner_work_dir: str = "planner_runtime"
    planner_log_dir: str = "planner_logs"

    remote_launcher: RemoteLauncherType = "ssh"

    worker_nodes: list[WorkerNodeConfig] = field(default_factory=list)

    startup_timeout_seconds: float = 30.0
    shutdown_timeout_seconds: float = 10.0

    verify_connectivity: bool = True


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    results_dir: str = "results"
    job_launch_mode: JobLaunchMode = "process"
    jobs: list[JobConfig] = field(default_factory=list)