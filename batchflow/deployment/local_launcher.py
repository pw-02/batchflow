from __future__ import annotations

import logging
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

from batchflow.deployment.runtime_handles import ManagedProcessHandle
from batchflow.worker.grpc_runtime import make_default_worker

LOGGER = logging.getLogger("batchflow.deployment.local_launcher")


def worker_process_entry(
    *,
    coordinator_addr: str,
    worker_id: str,
    fetch_host: str,
    fetch_port: int,
    cache_root: str,
    s3_threads: int,
    decode_transform_threads: int,
    poll_interval_seconds: float,
    transient_storage_backend: str,
) -> None:
    worker = make_default_worker(
        coordinator_addr=coordinator_addr,
        cache_root=cache_root,
        worker_id=worker_id,
        fetch_host=fetch_host,
        fetch_port=fetch_port,
        s3_threads=s3_threads,
        decode_transform_threads=decode_transform_threads,
        poll_interval_seconds=poll_interval_seconds,
        transient_storage_backend=transient_storage_backend,
    )
    worker.start()
    try:
        while True:
            time.sleep(3600)
    finally:
        worker.stop()


def launch_local_worker_process(
    *,
    coordinator_addr: str,
    worker_id: str,
    fetch_host: str,
    fetch_port: int,
    cache_root: Path,
    s3_threads: int,
    decode_transform_threads: int,
    poll_interval_seconds: float,
    transient_storage_backend: str,
) -> ManagedProcessHandle:
    ctx = mp.get_context("spawn")
    proc = ctx.Process(
        target=worker_process_entry,
        kwargs={
            "coordinator_addr": coordinator_addr,
            "worker_id": worker_id,
            "fetch_host": fetch_host,
            "fetch_port": fetch_port,
            "cache_root": str(cache_root),
            "s3_threads": s3_threads,
            "decode_transform_threads": decode_transform_threads,
            "poll_interval_seconds": poll_interval_seconds,
            "transient_storage_backend": transient_storage_backend,
        },
        name=worker_id,
        daemon=True,
    )
    proc.start()
    return ManagedProcessHandle(name=worker_id, process=proc)