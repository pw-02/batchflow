from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PlannerEndpoint:
    host: str
    port: int

    @property
    def addr(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WorkerNodeConfig:
    """
    One worker host.

    For now this can still be localhost, but the structure is ready for
    multi-node deployment later.
    """
    node_name: str
    host: str
    worker_count: int
    fetch_ports_start: int
    cache_root: str | Path
    launch_mode: str = "process"   # "thread" | "process" | "remote_service"


@dataclass(frozen=True)
class TrainerNodeConfig:
    """
    One trainer host.

    Usually the single-job case has one trainer node.
    """
    node_name: str
    host: str
    device: str = "auto"           # "auto" | "cpu" | "cuda" | "cuda:0"
    use_amp: bool | None = None    # None => auto-enable on CUDA


@dataclass(frozen=True)
class DeploymentConfig:
    planner: PlannerEndpoint
    worker_nodes: tuple[WorkerNodeConfig, ...]
    trainer_nodes: tuple[TrainerNodeConfig, ...]