from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ManagedProcessHandle:
    name: str
    process: Any

    def stop(self) -> None:
        if self.process is None:
            return
        try:
            if hasattr(self.process, "is_alive") and self.process.is_alive():
                self.process.terminate()
            if hasattr(self.process, "join"):
                self.process.join(timeout=5.0)
        except Exception:
            pass


@dataclass
class RemoteHandle:
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def stop(self) -> None:
        # no-op unless launcher-specific code overrides behavior
        return


@dataclass
class BatchflowDeploymentHandle:
    coordinator_handle: Any | None
    worker_handles: list[Any]
    coordinator_addr: str

    def stop(self) -> None:
        for handle in self.worker_handles:
            try:
                handle.stop()
            except Exception:
                pass

        if self.coordinator_handle is not None:
            try:
                self.coordinator_handle.stop()
            except Exception:
                pass