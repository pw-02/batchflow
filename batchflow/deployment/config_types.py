from __future__ import annotations

import socket
from dataclasses import dataclass, field
from typing import TypeVar

from omegaconf import DictConfig, OmegaConf


T = TypeVar("T")


@dataclass
class SchedulerConfig:
    lookahead_candidate_window: int = 8
    transient_default_ttl_seconds: int = 120

    urgency_weight: float = 8.0
    proximity_weight: float = 4.0
    reuse_weight: float = 3.0
    cost_weight: float = 2.0
    size_weight: float = 1.0
    ready_bonus: float = 100.0

    default_materialization_cost: float = 1.0
    default_batch_size_penalty: float = 1.0

    reusable_reuse_threshold: float = 1.5
    reusable_cost_threshold: float = 1.0
    ready_ahead_target: int = 4

    scheduling_mode: str = "coordinator_adaptive"
    trainer_feedback_weight: float = 0.5


@dataclass
class CoordinatorConfig:
    host: str = "127.0.0.1"
    port: int = 50051

    launch_mode: str = "local_process"
    work_dir: str = "coordinator_runtime"
    log_dir: str = "coordinator_logs"

    grpc_max_workers: int = 8
    lookahead_default: int = 32

    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    @property
    def addr(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass
class WorkerRuntimeConfig:
    worker_id: str = "worker-0"

    coordinator_addr: str = "127.0.0.1:50051"
    hostname: str = field(default_factory=socket.gethostname)
    capabilities: list[str] | None = None

    fetch_host: str = "127.0.0.1"
    fetch_port: int = 0

    poll_interval_seconds: float = 0.02
    heartbeat_interval_seconds: float = 2.0

    s3_threads: int = 4
    decode_transform_threads: int = 4

    transient_ttl_seconds: int = 60
    transient_storage_backend: str = "memory"

    enable_simulated_delay: bool = False
    records_per_second: float = 0.0


@dataclass
class WorkerNodeConfig:
    name: str = "local-node"
    host: str = "127.0.0.1"
    launch_mode: str = "local_process"

    worker_count: int = 1
    fetch_ports_start: int = 60061
    cache_root_dir: str = "worker_cache"

    runtime: WorkerRuntimeConfig = field(default_factory=WorkerRuntimeConfig)

    ssh_user: str | None = None
    ssh_key_path: str | None = None

    def worker_port(self, worker_index: int) -> int:
        return self.fetch_ports_start + worker_index


@dataclass
class DeploymentConfig:
    mode: str = "co-located"

    coordinator: CoordinatorConfig = field(default_factory=CoordinatorConfig)
    worker_nodes: list[WorkerNodeConfig] = field(default_factory=list)

    startup_timeout_seconds: float = 30.0
    shutdown_timeout_seconds: float = 10.0
    verify_connectivity: bool = True


def merge_dataclass(cls: type[T], cfg: DictConfig | dict) -> T:
    return OmegaConf.to_object(
        OmegaConf.merge(
            OmegaConf.structured(cls),
            cfg,
        )
    )


def parse_deployment_config(cfg: DictConfig) -> DeploymentConfig:
    return merge_dataclass(DeploymentConfig, cfg.deployment)


def make_worker_runtime_config(
    node: WorkerNodeConfig,
    worker_index: int,
    coordinator_addr: str,
) -> WorkerRuntimeConfig:
    base = node.runtime

    return WorkerRuntimeConfig(
        worker_id=f"{node.name}-worker-{worker_index}",
        coordinator_addr=coordinator_addr,
        hostname=node.host,
        capabilities=base.capabilities,
        fetch_host=node.host,
        fetch_port=node.worker_port(worker_index),
        poll_interval_seconds=base.poll_interval_seconds,
        heartbeat_interval_seconds=base.heartbeat_interval_seconds,
        s3_threads=base.s3_threads,
        decode_transform_threads=base.decode_transform_threads,
        transient_ttl_seconds=base.transient_ttl_seconds,
        transient_storage_backend=base.transient_storage_backend,
        enable_simulated_delay=base.enable_simulated_delay,
        records_per_second=base.records_per_second,
    )