from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class WorkerProcessHandle:
    process: Any
    stop_event: Any
    worker_id: str
    fetch_port: int


@dataclass
class RunningDeployment:
    """
    Live deployment returned by a launcher.

    planner_addr:
        Address trainers should use to contact the planner.
    """
    planner_addr: str
    planner_service: Any
    planner_server: Any
    store: Any
    cache_roots: list[Path]
    thread_workers: list[Any]
    process_workers: list[WorkerProcessHandle]

    def shutdown(self) -> None:
        # process-based workers
        for handle in self.process_workers:
            try:
                handle.stop_event.set()
            except Exception:
                pass

        for handle in self.process_workers:
            try:
                handle.process.join(timeout=10.0)
                if handle.process.is_alive():
                    handle.process.terminate()
                    handle.process.join(timeout=5.0)
            except Exception:
                pass

        # in-process workers
        for worker in self.thread_workers:
            try:
                worker.stop()
            except Exception:
                pass

        try:
            self.planner_service.shutdown()
        except Exception:
            pass

        try:
            self.planner_server.stop(0)
        except Exception:
            pass

        for cache_root in self.cache_roots:
            try:
                if cache_root.exists():
                    import shutil
                    shutil.rmtree(cache_root, ignore_errors=True)
            except Exception:
                pass