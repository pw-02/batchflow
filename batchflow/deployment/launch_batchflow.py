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
    DeploymentConfig,
    WorkerRuntimeConfig,
    make_worker_runtime_config,
    parse_deployment_config,
)
from batchflow.coordinator.batch_coordinator import BatchCoordinator
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler
from batchflow.coordinator.service import CoordinatorService
from batchflow.coordinator.store import CoordinatorStore
from batchflow.worker.grpc_runtime import make_worker


LOGGER = logging.getLogger("batchflow.deployment.launch_batchflow")


def setup_logging(base_dir: str | Path = "logs") -> Path:
    base_dir = Path(base_dir).resolve()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = base_dir / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "batchflow.log"

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | %(processName)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
        force=True,
    )

    return run_dir


def setup_worker_logging(worker_id: str, run_dir: str | Path) -> None:
    run_dir = Path(run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / f"worker-{worker_id}.log"

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | %(processName)s | "
            "%(name)s | %(message)s"
        ),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        ],
        force=True,
    )

    LOGGER.info("worker logging to %s", log_file)


class RuntimeHandle(Protocol):
    def stop(self) -> None:
        ...


@dataclass
class LocalCoordinatorHandle:
    server: Any

    def stop(self) -> None:
        LOGGER.info("Stopping coordinator")
        self.server.stop(0)


@dataclass
class ManagedProcessHandle:
    name: str
    process: mp.Process

    def stop(self) -> None:
        LOGGER.info("Stopping worker process: %s", self.name)

        if self.process.is_alive():
            self.process.terminate()

        self.process.join(timeout=5.0)

        if self.process.is_alive():
            LOGGER.warning("Force killing worker process: %s", self.name)
            self.process.kill()
            self.process.join(timeout=5.0)


def register_dataset_from_config(
    *,
    store: CoordinatorStore,
    cfg: DictConfig,
) -> None:
    dataset_cfg = cfg.dataset

    dataset_id = str(dataset_cfg.name)
    dataset_version = str(dataset_cfg.get("version", "v1"))
    prefix_uri = str(dataset_cfg.path)
    split = str(dataset_cfg.get("split", "train"))
    transform_name = str(dataset_cfg.transform_name)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        prefix_uri=prefix_uri,
        split=split,
        transform_name=transform_name,
        # force_rebuild=True,
        # extra_sample_metadata={
        #         "transform_name": transform_name,
        # },
    )

    store.register_dataset(manifest)

    LOGGER.info(
        "Registered dataset %s:%s samples=%s split=%s transform=%s path=%s",
        dataset_id,
        dataset_version,
        len(manifest.samples),
        split,
        transform_name,
        prefix_uri,
    )


def start_local_coordinator(
    coordinator_config: CoordinatorConfig,
    cfg: DictConfig,
) -> LocalCoordinatorHandle:
    store = CoordinatorStore()

    register_dataset_from_config(
        store=store,
        cfg=cfg,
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

    LOGGER.info(
        "Coordinator started addr=%s max_workers=%s scheduler=%s",
        coordinator_config.addr,
        coordinator_config.grpc_max_workers,
        coordinator_config.scheduler.scheduling_strategy,
    )

    return LocalCoordinatorHandle(server=server)


def worker_process_entry(
    worker_config: WorkerRuntimeConfig,
    cache_root: str,
    run_dir: str,
) -> None:
    setup_worker_logging(worker_config.worker_id, run_dir)

    LOGGER.info(
        "Starting worker process worker_id=%s coordinator=%s fetch_addr=%s:%s cache_root=%s",
        worker_config.worker_id,
        worker_config.coordinator_addr,
        worker_config.fetch_host,
        worker_config.fetch_port,
        cache_root,
    )

    worker = make_worker(
        config=worker_config,
        cache_root=cache_root,
    )
    worker.start()

    try:
        while True:
            time.sleep(3600)
    finally:
        worker.stop()


def launch_local_worker_process(
    *,
    worker_config: WorkerRuntimeConfig,
    cache_root: Path,
    run_dir: Path,
) -> ManagedProcessHandle:
    cache_root.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")

    process = ctx.Process(
        target=worker_process_entry,
        args=(worker_config, str(cache_root), str(run_dir)),
        name=worker_config.worker_id,
        daemon=True,
    )

    process.start()

    LOGGER.info(
        "Started worker process worker_id=%s pid=%s fetch_addr=%s:%s coordinator=%s cache_root=%s log_dir=%s",
        worker_config.worker_id,
        process.pid,
        worker_config.fetch_host,
        worker_config.fetch_port,
        worker_config.coordinator_addr,
        cache_root,
        run_dir,
    )

    return ManagedProcessHandle(
        name=worker_config.worker_id,
        process=process,
    )


def launch_batchflow(
    deployment_config: DeploymentConfig,
    run_dir: Path,
    cfg: DictConfig,
) -> list[RuntimeHandle]:
    handles: list[RuntimeHandle] = []

    coordinator_handle = start_local_coordinator(
        deployment_config.coordinator,
        cfg,
    )
    handles.append(coordinator_handle)

    time.sleep(1.0)

    for node in deployment_config.worker_nodes:
        for worker_index in range(node.worker_count):
            worker_config = make_worker_runtime_config(
                node=node,
                worker_index=worker_index,
                coordinator_addr=deployment_config.coordinator.addr,
            )

            worker_handle = launch_local_worker_process(
                worker_config=worker_config,
                cache_root=Path(node.cache_dir) / worker_config.worker_id,
                run_dir=run_dir,
            )

            handles.append(worker_handle)

    return handles


def stop_all(handles: list[RuntimeHandle]) -> None:
    LOGGER.info("Stopping BatchFlow")

    for handle in reversed(handles):
        try:
            handle.stop()
        except Exception:
            LOGGER.exception("Failed to stop runtime handle cleanly")

    LOGGER.info("BatchFlow stopped")


@hydra.main(config_path="../config", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    run_dir = setup_logging("logs")

    (run_dir / "config.yaml").write_text(
        OmegaConf.to_yaml(cfg),
        encoding="utf-8",
    )

    deployment_config = parse_deployment_config(cfg)
    handles: list[RuntimeHandle] = []

    def handle_shutdown_signal(signum: int, frame: Any) -> None:
        LOGGER.info("Received shutdown signal: %s", signum)
        stop_all(handles)
        raise SystemExit(0)

    signal.signal(signal.SIGINT, handle_shutdown_signal)
    signal.signal(signal.SIGTERM, handle_shutdown_signal)

    try:
        handles = launch_batchflow(
            deployment_config,
            run_dir,
            cfg,
        )
        LOGGER.info("BatchFlow is running. Press Ctrl+C to stop.")

        while True:
            time.sleep(1.0)

    finally:
        stop_all(handles)


if __name__ == "__main__":
    main()