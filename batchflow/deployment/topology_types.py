from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class coordinatorEndpoint:
    host: str
    port: int

    @property
    def addr(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True)
class WorkerPlacement:
    node_name: str
    host: str
    worker_index: int
    fetch_port: int
    cache_root_dir: str


LaunchKind = Literal["local_process", "ssh", "slurm", "k8s", "external"]