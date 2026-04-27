from __future__ import annotations

import logging
import multiprocessing as mp
import time
from dataclasses import dataclass

from batchflow.worker.grpc_runtime import make_default_worker

LOGGER = logging.getLogger("batchflow.worker.process_entry")


@dataclass(frozen=True)
class WorkerProcessConfig:
    coordinator_addr: str
    cache_root: str
    worker_id: str
    fetch_host: str
    fetch_port: int
    transform_name: str
    simulated_processing_delay_ms: float
    enable_simulated_delay: bool
    records_per_second: float
    s3_threads: int
    decode_transform_threads: int
    poll_interval_seconds: float
    transient_storage_backend: str


def worker_process_main(
    cfg: WorkerProcessConfig,
    stop_event: mp.synchronize.Event,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    worker = make_default_worker(
        coordinator_addr=cfg.coordinator_addr,
        cache_root=cfg.cache_root,
        worker_id=cfg.worker_id,
        fetch_host=cfg.fetch_host,
        fetch_port=cfg.fetch_port,
        transform_name=cfg.transform_name,
        simulated_processing_delay_ms=cfg.simulated_processing_delay_ms,
        enable_simulated_delay=cfg.enable_simulated_delay,
        records_per_second=cfg.records_per_second,
        s3_threads=cfg.s3_threads,
        decode_transform_threads=cfg.decode_transform_threads,
        poll_interval_seconds=cfg.poll_interval_seconds,
        transient_storage_backend=cfg.transient_storage_backend,
    )

    LOGGER.info(
        "starting worker process worker_id=%s fetch_port=%s",
        cfg.worker_id,
        cfg.fetch_port,
    )

    try:
        worker.start()

        while not stop_event.is_set():
            time.sleep(0.25)

    except KeyboardInterrupt:
        LOGGER.info("worker process interrupted worker_id=%s", cfg.worker_id)

    finally:
        try:
            worker.stop()
        except Exception:
            LOGGER.exception("failed to stop worker_id=%s cleanly", cfg.worker_id)

        LOGGER.info("worker process exiting worker_id=%s", cfg.worker_id)