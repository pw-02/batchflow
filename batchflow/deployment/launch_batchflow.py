from __future__ import annotations

import logging
import multiprocessing as mp
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import hydra
from omegaconf import DictConfig, OmegaConf

from batchflow.common.core import Dataset
from batchflow.config.config_types import (
    CoordinatorConfig,
    DatasetConfig,
    DeploymentConfig,
    WorkerConfig,
    parse_dataset_config,
    parse_deployment_config,
)
from batchflow.coordinator.dataset_builder import (
    build_s3_imagefolder_dataset,
    build_synthetic_dataset,
)
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.service import CoordinatorService
from batchflow.data_worker.data_worker import DataWorker


LOGGER = logging.getLogger("batchflow.service")


def _log_level(level: str | int) -> int:
    if isinstance(level, int):
        return level
    return getattr(logging, level.upper(), logging.INFO)


def _is_synthetic_memory_uri(prefix_uri: str) -> bool:
    return prefix_uri == "memory://synthetic" or prefix_uri.startswith(
        "memory://synthetic/"
    )


def setup_logging(
    base_dir: str | Path = "logs",
    level: str | int = "INFO",
) -> Path:
    run_dir = Path(base_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "batchflow.log"
    log_level = _log_level(level)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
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
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / f"worker-{worker_id}.log"
    log_level = _log_level(level)

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
        force=True,
    )

    LOGGER.disabled = False
    LOGGER.setLevel(log_level)
    LOGGER.propagate = True


class RuntimeHandle(Protocol):
    def stop(self) -> None:
        ...


@dataclass
class LocalCoordinatorHandle:
    server: Any
    coordinator_service: CoordinatorService

    def stop(self) -> None:
        LOGGER.info("Stopping coordinator")
        self.coordinator_service.shutdown()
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


def build_registered_dataset_from_config(
dataset_config: DatasetConfig,) -> Dataset:
    prefix_uri = str(dataset_config.prefix_uri)

    LOGGER.info("Preparing dataset %r", dataset_config.dataset_id)
    LOGGER.info("  source:     %s", prefix_uri)
    LOGGER.info("  split:      %s", dataset_config.split)
    LOGGER.info("  transform:  %s", dataset_config.transform_name)
    LOGGER.info("  batch size: %s", dataset_config.batch_size)
    LOGGER.info("  drop last:  %s", dataset_config.drop_last)
    LOGGER.info("  shuffle:    %s", dataset_config.shuffle)
    LOGGER.info("  seed:       %s", dataset_config.seed)

    if prefix_uri.startswith("s3://"):
        return build_s3_imagefolder_dataset(
            dataset_id=str(dataset_config.dataset_id),
            prefix_uri=prefix_uri,
            batch_size=dataset_config.batch_size,
            split=str(dataset_config.split),
            transform_name=dataset_config.transform_name,
            drop_last=dataset_config.drop_last,
            shuffle=dataset_config.shuffle,
            seed=dataset_config.seed,
            force_rebuild=False,
        )

    if _is_synthetic_memory_uri(prefix_uri):
        return build_synthetic_dataset(
            dataset_id=str(dataset_config.dataset_id),
            prefix_uri=prefix_uri,
            num_samples=dataset_config.num_samples,
            batch_size=dataset_config.batch_size,
            transform_name=dataset_config.transform_name,
            drop_last=dataset_config.drop_last,
            shuffle=dataset_config.shuffle,
            seed=dataset_config.seed,
        )

    raise ValueError(f"Unsupported dataset prefix_uri: {prefix_uri}")


def start_coordinator(
    coordinator_config: CoordinatorConfig,
    dataset_config: DatasetConfig,
) -> LocalCoordinatorHandle:
    LOGGER.info("Starting coordinator")
    LOGGER.info("  address:          %s", coordinator_config.addr)
    LOGGER.info("  grpc max workers: %s", coordinator_config.grpc_max_workers)
    LOGGER.info("  scheduler:        %s", coordinator_config.scheduler.scheduling_strategy)

    coordinator_service = CoordinatorService(config=coordinator_config)

    dataset = build_registered_dataset_from_config(dataset_config)
    coordinator_service.register_dataset(dataset)

    LOGGER.info(
        "Dataset ready: %s, samples=%s, batch_size=%s",
        dataset.dataset_id,
        dataset.sample_count,
        dataset.batch_size,
    )

    server = serve_grpc(
        coordinator_service,
        host=coordinator_config.host,
        port=coordinator_config.port,
        grpc_max_workers=coordinator_config.grpc_max_workers,
    )

    LOGGER.info("Coordinator ready")

    return LocalCoordinatorHandle(
        server=server,
        coordinator_service=coordinator_service,
    )


def worker_process_entry(
    worker_config: WorkerConfig,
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
    LOGGER.info("  coordinator: %s", worker_config.coordinator_address)
    LOGGER.info("  hostname:    %s", worker_config.hostname)
    LOGGER.info("  fetch:       %s:%s", worker_config.fetch_host, worker_config.fetch_port)

    worker = DataWorker(
        worker_id=worker_config.worker_id,
        coordinator_address=worker_config.coordinator_address,
        hostname=worker_config.hostname,
        fetch_host=worker_config.fetch_host,
        fetch_port=worker_config.fetch_port,
        poll_interval_seconds=worker_config.poll_interval_seconds,
        heartbeat_interval_seconds=worker_config.heartbeat_interval_seconds,
        s3_fetch_threads=worker_config.s3_fetch_threads,
        decode_threads=worker_config.decode_threads,
        transient_ttl=worker_config.transient_ttl,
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
    run_dir: Path,
    log_level: str | int = "INFO",
) -> ManagedProcessHandle:
    run_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    process = ctx.Process(
        target=worker_process_entry,
        args=(
            worker_config,
            str(run_dir),
            log_level,
        ),
        name=worker_config.worker_id,
        daemon=True,
    )

    process.start()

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
    run_dir.mkdir(parents=True, exist_ok=True)

    handles: list[RuntimeHandle] = []

    coordinator_handle = start_coordinator(
        coordinator_config=deployment_config.coordinator,
        dataset_config=dataset_config,
    )
    handles.append(coordinator_handle)

    time.sleep(1.0)

    worker_count = sum(host.worker_count for host in deployment_config.worker_hosts)
    LOGGER.info("Starting %s worker(s)", worker_count)

    for worker_host in deployment_config.worker_hosts:
        LOGGER.info("Worker host: %s", worker_host.id)
        LOGGER.info("  hostname:    %s", worker_host.hostname)
        LOGGER.info("  num workers: %s", worker_host.worker_count)

        for worker_index in range(worker_host.worker_count):
            worker_config = WorkerConfig(
                worker_id=f"{worker_host.id}-worker-{worker_index}",
                coordinator_address=deployment_config.coordinator.addr,
                hostname=worker_host.hostname,
                fetch_host=worker_host.hostname,
                fetch_port=worker_host.worker_port(worker_index),
                poll_interval_seconds=worker_host.worker_config.poll_interval_seconds,
                heartbeat_interval_seconds=(
                    worker_host.worker_config.heartbeat_interval_seconds
                ),
                s3_fetch_threads=worker_host.worker_config.s3_fetch_threads,
                decode_threads=worker_host.worker_config.decode_threads,
                transient_ttl=worker_host.worker_config.transient_ttl,
            )

            worker_handle = launch_local_worker_process(
                worker_config=worker_config,
                run_dir=run_dir,
                log_level=log_level,
            )
            handles.append(worker_handle)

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
    shutdown_complete = False

    def shutdown() -> None:
        nonlocal shutdown_complete

        if shutdown_complete:
            return

        shutdown_complete = True
        stop_all(handles)

    def handle_shutdown_signal(signum: int, frame: Any) -> None:
        LOGGER.info("Shutdown signal received: %s", signum)
        shutdown()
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

        LOGGER.debug("Press Ctrl+C to stop")

        while True:
            time.sleep(1.0)

    finally:
        shutdown()


if __name__ == "__main__":
    main()