from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeVar

from omegaconf import DictConfig, OmegaConf


T = TypeVar("T")


@dataclass
class SchedulerConfig:
    candidate_window_size: int = 8

    # Which job should be prioritized?
    job_urgency_weight: float = 8.0

    # Which batch within that job should be prioritized?
    batch_proximity_weight: float = 4.0

    reuse_weight: float = 3.0
    materialization_cost_weight: float = 1.0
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
    dataset_id: str = "synthetic-dataset"
    prefix_uri: str = "memory://synthetic"
    split: str = "train"
    transform_name: str | None = None

    # Used for synthetic dataset generation. Not required for real datasets.
    num_samples: int = 0

    batch_size: int = 64
    drop_last: bool = False
    shuffle: bool = True
    seed: int = 123

    # Synthetic torch only.
    input_shape: tuple[int, ...] = (3, 32, 32)
    num_classes: int = 10


@dataclass
class WorkerConfig:
    worker_id: str = "worker-0"
    coordinator_address: str = "127.0.0.1:50051"
    hostname: str = "127.0.0.1"
    fetch_host: str = "127.0.0.1"
    fetch_port: int = 0

    poll_interval_seconds: float = 0.02
    heartbeat_interval_seconds: float = 2.0
    s3_fetch_threads: int = 4
    decode_threads: int = 4
    transient_ttl: int = 60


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


def parse_dataset_config(cfg: DictConfig) -> DatasetConfig:
    return merge_dataclass(DatasetConfig, cfg.dataset)


def make_worker_config(
    *,
    node: WorkerHostConfig,
    worker_index: int,
    coordinator_address: str,
) -> WorkerConfig:
    base = node.worker_config

    return WorkerConfig(
        worker_id=f"{node.id}-worker-{worker_index}",
        coordinator_address=coordinator_address,
        hostname=node.hostname,
        fetch_host=node.hostname,
        fetch_port=node.worker_port(worker_index),
        poll_interval_seconds=base.poll_interval_seconds,
        heartbeat_interval_seconds=base.heartbeat_interval_seconds,
        s3_fetch_threads=base.s3_fetch_threads,
        decode_threads=base.decode_threads,
        transient_ttl=base.transient_ttl,
    )