from __future__ import annotations

import logging
import multiprocessing as mp
import signal
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import hydra
from omegaconf import DictConfig, OmegaConf

from batchflow.config.config_types import (
    CoordinatorConfig,
    DatasetConfig,
    DeploymentConfig,
    WorkerHostConfig,
    WorkerConfig,

    parse_dataset_config,
    parse_deployment_config,
)
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
from batchflow.worker.grpc_runtime import make_worker


LOGGER = logging.getLogger("batchflow.service")


def _log_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    return getattr(logging, level.upper(), logging.INFO)


def setup_logging(
    base_dir: str | Path = "logs",
    level: str | int = "INFO",
) -> Path:
    base_dir = Path(base_dir).resolve()
    # timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # run_dir = base_dir / timestamp
    run_dir = base_dir
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "batchflow.log"
    log_level = _log_level(level)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        # datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
        force=True,
    )

    LOGGER.disabled = False
    LOGGER.setLevel(log_level)
    LOGGER.propagate = True

    return run_dir


def setup_worker_logging(
    worker_id: str,
    run_dir: str | Path,
    level: str | int = "INFO",
) -> None:
    log_file = Path(run_dir).resolve() / f"worker-{worker_id}.log"
    log_level = _log_level(level)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        # datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
        force=True,
    )

    LOGGER.disabled = False
    LOGGER.setLevel(log_level)
    LOGGER.propagate = True

    LOGGER.info("Worker log file: %s", log_file)


class RuntimeHandle(Protocol):
    def stop(self) -> None:
        ...


@dataclass
class LocalCoordinatorHandle:
    server: Any

    def stop(self) -> None:
        LOGGER.info("Stopping coordinator")
        self.server.stop(0)
        LOGGER.info("Coordinator stopped")


@dataclass
class ManagedProcessHandle:
    name: str
    process: mp.Process

    def stop(self) -> None:
        LOGGER.info("Stopping worker: %s", self.name)

        if self.process.is_alive():
            self.process.terminate()

        self.process.join(timeout=5.0)

        if self.process.is_alive():
            LOGGER.warning("Worker did not stop cleanly; killing: %s", self.name)
            self.process.kill()
            self.process.join(timeout=5.0)

        LOGGER.info(
            "Worker stopped: %s, exitcode=%s",
            self.name,
            self.process.exitcode,
        )


def register_dataset_from_config(
    *,
    store: CoordinatorStore,
    dataset_config: DatasetConfig,
) -> None:
    LOGGER.info("Preparing dataset %r", dataset_config.dataset_id)
    LOGGER.info("  source:    %s", dataset_config.prefix_uri)
    LOGGER.info("  split:     %s", dataset_config.split)
    LOGGER.info("  transform: %s", dataset_config.transform_name)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=str(dataset_config.dataset_id),
        prefix_uri=str(dataset_config.prefix_uri),
        split=str(dataset_config.split),
        transform_name=dataset_config.transform_name,
        force_rebuild=False,
    )

    store.register_dataset(manifest)

    LOGGER.info(
        "Dataset ready: %s, %s samples",
        manifest.dataset_id,
        manifest.sample_count(),
    )


def start_coordinator(
    coordinator_config: CoordinatorConfig,
    dataset_config: DatasetConfig,
) -> LocalCoordinatorHandle:
    LOGGER.info("Starting coordinator")
    LOGGER.info("  address:     %s", coordinator_config.addr)
    LOGGER.info("  max workers: %s", coordinator_config.grpc_max_workers)
    LOGGER.info("  scheduler:   %s", coordinator_config.scheduler.scheduling_strategy)

    store = CoordinatorStore()

    register_dataset_from_config(
        store=store,
        dataset_config=dataset_config,
    )

    batch_coordinator = BatchCoordinator(
        default_lookahead=coordinator_config.default_lookahead
    )
    scheduler = BatchflowScheduler(coordinator_config.scheduler)

    coordinator_service = CoordinatorService(
        store=store,
        batch_coordinator=batch_coordinator,
        scheduler=scheduler,
    )

    server = serve_grpc(
        coordinator_service,
        host=coordinator_config.host,
        port=coordinator_config.port,
        max_workers=coordinator_config.grpc_max_workers,
    )

    LOGGER.info("Coordinator ready")

    return LocalCoordinatorHandle(server=server)


def worker_process_entry(
    worker_config: WorkerConfig,
    cache_root: str,
    run_dir: str,
    log_level: str | int = "INFO",
) -> None:
    setup_worker_logging(
        worker_id=worker_config.worker_id,
        run_dir=run_dir,
        level=log_level,
    )

    LOGGER.info("Starting worker")
    LOGGER.info("  id:          %s", worker_config.worker_id)
    LOGGER.info("  coordinator: %s", worker_config.coordinator_addr)
    LOGGER.info("  fetch:       %s:%s", worker_config.fetch_host, worker_config.fetch_port)
    LOGGER.info("  cache:       %s", cache_root)

    worker = make_worker(
        config=worker_config,
        cache_root=cache_root,
    )

    try:
        worker.start()
        LOGGER.info("Worker ready: %s", worker_config.worker_id)

        while True:
            time.sleep(3600)

    finally:
        LOGGER.info("Worker shutting down: %s", worker_config.worker_id)
        worker.stop()
        LOGGER.info("Worker shutdown complete: %s", worker_config.worker_id)


def launch_local_worker_process(
    *,
    worker_config: WorkerConfig,
    cache_root: Path,
    run_dir: Path,
    log_level: str | int = "INFO",
) -> ManagedProcessHandle:
    cache_root.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")

    process = ctx.Process(
        target=worker_process_entry,
        args=(
            worker_config,
            str(cache_root),
            str(run_dir),
            log_level,
        ),
        name=worker_config.worker_id,
        daemon=True,
    )

    process.start()

    LOGGER.info(
        "Worker ready: %s, pid=%s",
        worker_config.worker_id,
        process.pid,
    )

    return ManagedProcessHandle(
        name=worker_config.worker_id,
        process=process,
    )


def launch_colocated_batchflow(
    deployment_config: DeploymentConfig,
    dataset_config: DatasetConfig,
    run_dir: Path,
    log_level: str | int = "INFO",
) -> list[RuntimeHandle]:


    handles: list[RuntimeHandle] = []

    coordinator_handle = start_coordinator(
        deployment_config.coordinator,
        dataset_config,
    )
    handles.append(coordinator_handle)

    time.sleep(1.0)

    worker_count = sum(host.worker_count for host in deployment_config.worker_hosts)
    LOGGER.info("Starting %s worker(s)", worker_count)
    
    for worker_host in deployment_config.worker_hosts:
        LOGGER.info("Worker host: %s", worker_host.id)
        LOGGER.info("  hostname:   %s", worker_host.hostname)
        LOGGER.info("  workers:   %s", worker_host.worker_count)
        LOGGER.info("  cache dir: %s", worker_host.cache_dir)

        for worker_index in range(worker_host.worker_count):
            worker_config = WorkerConfig(
                worker_id=f"{worker_host.id}-worker-{worker_index}",
                coordinator_addr=deployment_config.coordinator.addr,
                hostname=worker_host.hostname,
                fetch_port=worker_host.worker_port(worker_index),
                poll_interval_seconds=worker_host.worker_config.poll_interval_seconds,
                heartbeat_interval_seconds=worker_host.worker_config.heartbeat_interval_seconds,
                s3_fetch_threads=worker_host.worker_config.s3_fetch_threads,
                decode_threads=worker_host.worker_config.decode_threads,
                transient_ttl=worker_host.worker_config.transient_ttl,
                transient_storage=worker_host.worker_config.transient_storage,
                enable_simulated_delay=worker_host.worker_config.enable_simulated_delay,
                records_per_second=worker_host.worker_config.records_per_second,
            )

            worker_handle = launch_local_worker_process(
                worker_config=worker_config,
                cache_root=Path(worker_host.cache_dir) / worker_config.worker_id,
                run_dir=run_dir,
                log_level=log_level,
            )
            handles.append(worker_handle)



    LOGGER.info("BatchFlow ready")
    return handles


def stop_all(handles: list[RuntimeHandle]) -> None:
    LOGGER.info("Stopping BatchFlow")

    for handle in reversed(handles):
        try:
            handle.stop()
        except Exception:
            LOGGER.exception("Failed to stop runtime handle: %s", handle)

    LOGGER.info("BatchFlow stopped")


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    log_level = cfg.logging.level
    
    run_dir = setup_logging(
        base_dir="batchflow/logs",
        level=log_level,
    )

    config_path = run_dir / "config.yaml"
    config_path.write_text(
        OmegaConf.to_yaml(cfg),
        encoding="utf-8",
    )

    LOGGER.info("BatchFlow launch started")
    LOGGER.info("Logs: %s", run_dir)
    LOGGER.info("Config saved: %s", config_path)

    deployment_config = parse_deployment_config(cfg.deployment)
    dataset_config = parse_dataset_config(cfg.dataset)
    handles: list[RuntimeHandle] = []

    def handle_shutdown_signal(signum: int, frame: Any) -> None:
        LOGGER.info("Shutdown signal received: %s", signum)
        stop_all(handles)
        raise SystemExit(0)

    signal.signal(signal.SIGINT, handle_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)

    try:
        handles = launch_colocated_batchflow(
            deployment_config=deployment_config,
            dataset_config=dataset_config,
            run_dir=run_dir,
            log_level=log_level,
        )

        LOGGER.info("Press Ctrl+C to stop")

        while True:
            time.sleep(1.0)

    finally:
        stop_all(handles)


if __name__ == "__main__":
    main()