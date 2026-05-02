from __future__ import annotations

import socket
from dataclasses import dataclass, field
from typing import TypeVar

from omegaconf import DictConfig, OmegaConf


T = TypeVar("T")

@dataclass
class SchedulerConfig:
    candidate_window_size: int = 8

    job_urgency_weight: float = 8.0 #which job?
    batch_proximity_weight: float = 4.0 #which batch within that job?
    reuse_weight: float = 3.0
    materialization_cost_weight: float = 1.0
    # batch_size_penalty_weight: float = 1.0
    ready_cache_bonus: float = 100.0

    reuse_threshold: float = 1.5
    cache_cost_threshold: float = 1.0
    target_ready_batches: int = 4

    scheduling_strategy: str = "adaptive"
    trainer_bottleneck_weight: float = 0.5


@dataclass
class CoordinatorConfig:
    host: str = "127.0.0.1"
    port: int = 50051
    grpc_max_workers: int = 8
    default_lookahead: int = 32
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)

    @property
    def addr(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass
class DatasetConfig:
    dataset_id: str
    prefix_uri: str
    split: str
    transform_name: str
    num_samples: int = 0 #used for synthetic manifest generation, not required for real datasets

@dataclass
class WorkerConfig:
    worker_id: str = "worker-0"

    coordinator_addr: str = "127.0.0.1:50051"
    hostname: str = "127.0.0.1"

    fetch_host: str = "127.0.0.1"
    fetch_port: int = 0

    poll_interval_seconds: float = 0.02
    heartbeat_interval_seconds: float = 2.0

    s3_fetch_threads: int = 4
    decode_threads: int = 4

    transient_ttl: int = 60
    transient_storage: str = "memory"

    enable_simulated_delay: bool = False
    records_per_second: float = 0.0

@dataclass
class WorkerHostConfig:
    id: str = "local-node"
    hostname: str = "127.0.0.1"
    worker_count: int = 1
    worker_port_start: int = 60061
    cache_dir: str = "worker_cache"
    worker_config: WorkerConfig = field(default_factory=WorkerConfig)
    def worker_port(self, worker_index: int) -> int:
        return self.worker_port_start + worker_index

@dataclass
class DeploymentConfig:
    mode: str = "co-located"

    coordinator: CoordinatorConfig = field(default_factory=CoordinatorConfig)
    worker_hosts: list[WorkerHostConfig] = field(default_factory=list)
    # dataset: DatasetConfig = field(default_factory=DatasetConfig)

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
    return merge_dataclass(DeploymentConfig, cfg)

def parse_dataset_config(cfg: DictConfig) -> DatasetConfig:
    return merge_dataclass(DatasetConfig, cfg)


def make_worker_config(
    *,
    node: WorkerHostConfig,
    worker_index: int,
    coordinator_addr: str,
) -> WorkerConfig:
    base = node.worker_config

    return WorkerConfig(
        worker_id=f"{node.id}-worker-{worker_index}",
        coordinator_addr=coordinator_addr,
        hostname=node.hostname,
        fetch_host=node.hostname,
        fetch_port=node.worker_port(worker_index),
        poll_interval_seconds=base.poll_interval_seconds,
        heartbeat_interval_seconds=base.heartbeat_interval_seconds,
        s3_fetch_threads=base.s3_fetch_threads,
        decode_threads=base.decode_threads,
        transient_ttl=base.transient_ttl,
        transient_storage=base.transient_storage,
        enable_simulated_delay=base.enable_simulated_delay,
        records_per_second=base.records_per_second,
    )