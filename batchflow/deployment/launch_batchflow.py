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
    build_synthetic_json_dataset,
    build_synthetic_torch_dataset,
)
from batchflow.coordinator.grpc_service import serve_grpc
from batchflow.coordinator.service import CoordinatorService
from batchflow.data_worker.data_worker import DataWorker


LOGGER = logging.getLogger("batchflow.launch")


def _log_level(level: str | int) -> int:
    if isinstance(level, int):
        return level

    return getattr(logging, str(level).upper(), logging.INFO)


def _reenable_batchflow_loggers(log_level: int) -> None:
    logging.disable(logging.NOTSET)

    for name, logger_obj in logging.Logger.manager.loggerDict.items():
        if not name.startswith("batchflow"):
            continue

        if isinstance(logger_obj, logging.Logger):
            logger_obj.disabled = False
            logger_obj.setLevel(log_level)
            logger_obj.propagate = True

    batchflow_logger = logging.getLogger("batchflow")
    batchflow_logger.disabled = False
    batchflow_logger.setLevel(log_level)
    batchflow_logger.propagate = True


def _is_synthetic_memory_uri(prefix_uri: str) -> bool:
    return (
        prefix_uri == "memory://synthetic"
        or prefix_uri.startswith("memory://synthetic/")
    )


def setup_logging(
    base_dir: str | Path = "logs",
    level: str | int = "INFO",
) -> Path:
    run_dir = Path(base_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "batchflow.log"
    log_level = _log_level(level)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)

    _reenable_batchflow_loggers(log_level)

    LOGGER.info("Logging initialized log_file=%s level=%s", log_file, level)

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

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(log_level)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(log_level)
    stream_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    root_logger.addHandler(stream_handler)
    root_logger.addHandler(file_handler)

    _reenable_batchflow_loggers(log_level)

    logging.getLogger("batchflow.worker_process").info(
        "Worker logging initialized worker_id=%s log_file=%s level=%s",
        worker_id,
        log_file,
        level,
    )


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
        LOGGER.info("Stopping worker %s", self.name)

        if self.process.is_alive():
            self.process.terminate()

        self.process.join(timeout=5.0)

        if self.process.is_alive():
            LOGGER.warning("Worker did not stop cleanly, killing %s", self.name)
            self.process.kill()
            self.process.join(timeout=5.0)

        LOGGER.info(
            "Worker stopped name=%s exitcode=%s",
            self.name,
            self.process.exitcode,
        )


def build_registered_dataset_from_config(
    dataset_config: DatasetConfig,
    force_rebuild = False
) -> Dataset:
    prefix_uri = str(dataset_config.prefix_uri)

    LOGGER.info("Preparing dataset %s", dataset_config.dataset_id)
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
            force_rebuild=force_rebuild,
        )

    if _is_synthetic_memory_uri(prefix_uri):
        return build_synthetic_json_dataset(
            dataset_id=str(dataset_config.dataset_id),
            prefix_uri=prefix_uri,
            num_samples=dataset_config.num_samples,
            batch_size=dataset_config.batch_size,
            transform_name=dataset_config.transform_name,
            drop_last=dataset_config.drop_last,
            shuffle=dataset_config.shuffle,
            seed=dataset_config.seed,
        )
    
    if _is_synthetic_torch_memory_uri(prefix_uri):
        return build_synthetic_torch_dataset(
            dataset_id=str(dataset_config.dataset_id),
            prefix_uri=prefix_uri,
            num_samples=dataset_config.num_samples,
            batch_size=dataset_config.batch_size,
            input_shape=tuple(dataset_config.input_shape),
            num_classes=dataset_config.num_classes,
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
    LOGGER.info(
        "  scheduler:        %s",
        coordinator_config.scheduler.scheduling_strategy,
    )

    coordinator_service = CoordinatorService(config=coordinator_config)

    dataset = build_registered_dataset_from_config(dataset_config)
    coordinator_service.register_dataset(dataset)

    LOGGER.info(
        "Dataset ready id=%s samples=%s batch_size=%s "
        "dataset_format=%s payload_format=%s",
        dataset.dataset_id,
        dataset.sample_count,
        dataset.batch_size,
        dataset.dataset_format,
        dataset.payload_format.value,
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

    logger = logging.getLogger("batchflow.worker_process")

    logger.info("Starting worker process")
    logger.info("  worker_id:   %s", worker_config.worker_id)
    logger.info("  coordinator: %s", worker_config.coordinator_address)
    logger.info("  hostname:    %s", worker_config.hostname)
    logger.info(
        "  fetch_addr:  %s:%s",
        worker_config.fetch_host,
        worker_config.fetch_port,
    )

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

        logger.info("Worker ready worker_id=%s", worker_config.worker_id)

        while True:
            time.sleep(3600)

    except KeyboardInterrupt:
        logger.info("Worker received KeyboardInterrupt worker_id=%s", worker_config.worker_id)

    finally:
        logger.info("Worker shutting down worker_id=%s", worker_config.worker_id)
        worker.stop()
        logger.info(
            "Worker shutdown complete worker_id=%s",
            worker_config.worker_id,
        )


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
        args=(worker_config, str(run_dir), log_level),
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
        LOGGER.info("Worker host %s", worker_host.id)
        LOGGER.info("  hostname:    %s", worker_host.hostname)
        LOGGER.info("  num workers: %s", worker_host.worker_count)

        for worker_index in range(worker_host.worker_count):
            worker_config = WorkerConfig(
                worker_id=f"{worker_host.id}-worker-{worker_index}",
                coordinator_address=deployment_config.coordinator.addr,
                hostname=worker_host.hostname,
                fetch_host=worker_host.hostname,
                fetch_port=worker_host.worker_port(worker_index),
                poll_interval_seconds=(
                    worker_host.worker_config.poll_interval_seconds
                ),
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
            LOGGER.exception("Failed to stop runtime handle %s", handle)

    LOGGER.info("BatchFlow stopped")


def _install_signal_handlers(handles: list[RuntimeHandle]) -> None:
    def _handle_signal(signum, frame) -> None:
        LOGGER.info("Received signal=%s, stopping BatchFlow", signum)
        stop_all(handles)
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

def _is_synthetic_torch_memory_uri(prefix_uri: str) -> bool:
    return (
        prefix_uri == "memory://synthetic-torch"
        or prefix_uri.startswith("memory://synthetic-torch/")
    )

@hydra.main(
    version_base=None,
    config_path="../config",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    run_dir_value = (
        cfg.get("run_dir", None)
        or cfg.get("runtime_dir", None)
        or "logs/batchflow"
    )

    logging_cfg = cfg.get("logging", {})
    log_level = logging_cfg.get("level", "INFO") if logging_cfg is not None else "INFO"

    run_dir = setup_logging(
        base_dir=run_dir_value,
        level=log_level,
    )

    # LOGGER.info("Loaded config:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    deployment_config = parse_deployment_config(cfg)
    dataset_config = parse_dataset_config(cfg)

    handles: list[RuntimeHandle] = []

    try:
        handles = launch_colocated_batchflow(
            deployment_config=deployment_config,
            dataset_config=dataset_config,
            run_dir=run_dir,
            log_level=log_level,
        )

        _install_signal_handlers(handles)

        # LOGGER.info("BatchFlow deployment running. Press Ctrl+C to stop.")

        while True:
            time.sleep(3600)

    except KeyboardInterrupt:
        LOGGER.info("BatchFlow received KeyboardInterrupt")

    except Exception:
        LOGGER.exception("BatchFlow deployment failed")
        raise

    finally:
        stop_all(handles)


if __name__ == "__main__":



    mp.freeze_support()
    main()