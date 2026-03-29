from __future__ import annotations

import logging
import multiprocessing as mp
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.worker.grpc_runtime import make_default_worker

from deployment.runtime_handles import RunningDeployment, WorkerProcessHandle
from deployment.topology_types import DeploymentConfig

LOGGER = logging.getLogger("batchflow.deployment.local_launcher")


@dataclass(frozen=True)
class WorkerProcessConfig:
    planner_addr: str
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
    stop_event: Any,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    worker = make_default_worker(
        planner_addr=cfg.planner_addr,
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

    try:
        worker.start()
        while not stop_event.is_set():
            time.sleep(0.25)
    finally:
        try:
            worker.stop()
        except Exception:
            LOGGER.exception("failed to stop worker process cleanly worker_id=%s", cfg.worker_id)


def launch_local_deployment(
    *,
    deployment: DeploymentConfig,
    workload: Any,
    system: Any,
) -> tuple[RunningDeployment, int]:
    """
    Launch planner + local workers according to the topology.
    Returns:
      - RunningDeployment
      - num_classes from the manifest
    """

    planner = deployment.planner

    manifest = build_s3_imagefolder_manifest(
        dataset_id=workload.dataset_name,
        dataset_version=workload.dataset_version,
        prefix_uri=workload.dataset_uri,
        split=workload.split,
        region_name=workload.region_name,
        extra_sample_metadata={
            "transform_name": workload.transform_name,
            "simulated_processing_delay_ms": str(workload.simulated_processing_delay_ms),
        },
    )
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(
        lookahead_default=system.batchflow_lookahead_batches,
    )
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=system.lookahead_candidate_window,
            reusable_reuse_threshold=system.reusable_reuse_threshold,
            reusable_cost_threshold=system.reusable_cost_threshold,
            ready_ahead_target=system.scheduler_ready_ahead_target,
            scheduling_mode=system.scheduler_mode,
            trainer_feedback_weight=system.trainer_feedback_weight,
        )
    )
    planner_service = PlannerService(
        store=store,
        batch_planner=batch_planner,
        scheduler=scheduler,
    )
    planner_service.register_dataset(manifest)

    planner_server = serve_grpc(
        planner_service,
        host=planner.host,
        port=planner.port,
        max_workers=8,
    )

    planner_addr = planner.addr

    thread_workers: list[Any] = []
    process_workers: list[WorkerProcessHandle] = []
    cache_roots: list[Path] = []

    ctx = mp.get_context("spawn")

    for node in deployment.worker_nodes:
        cache_root = Path(node.cache_root)
        if cache_root.exists():
            shutil.rmtree(cache_root, ignore_errors=True)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_roots.append(cache_root)

        for i in range(node.worker_count):
            worker_id = f"{node.node_name}-worker-{i}"
            fetch_port = node.fetch_ports_start + i

            if node.launch_mode == "process":
                stop_event = ctx.Event()
                proc_cfg = WorkerProcessConfig(
                    planner_addr=planner_addr,
                    cache_root=str(cache_root),
                    worker_id=worker_id,
                    fetch_host=node.host,
                    fetch_port=fetch_port,
                    transform_name=workload.transform_name,
                    simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
                    enable_simulated_delay=False,
                    records_per_second=0.0,
                    s3_threads=system.batchflow_s3_threads,
                    decode_transform_threads=system.batchflow_decode_transform_threads,
                    poll_interval_seconds=system.batchflow_worker_poll_interval_seconds,
                    transient_storage_backend=system.transient_storage_backend,
                )
                proc = ctx.Process(
                    target=worker_process_main,
                    args=(proc_cfg, stop_event),
                    daemon=False,
                    name=worker_id,
                )
                proc.start()
                process_workers.append(
                    WorkerProcessHandle(
                        process=proc,
                        stop_event=stop_event,
                        worker_id=worker_id,
                        fetch_port=fetch_port,
                    )
                )
            elif node.launch_mode == "thread":
                worker = make_default_worker(
                    planner_addr=planner_addr,
                    cache_root=str(cache_root),
                    worker_id=worker_id,
                    fetch_host=node.host,
                    fetch_port=fetch_port,
                    transform_name=workload.transform_name,
                    simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
                    enable_simulated_delay=False,
                    records_per_second=0.0,
                    s3_threads=system.batchflow_s3_threads,
                    decode_transform_threads=system.batchflow_decode_transform_threads,
                    poll_interval_seconds=system.batchflow_worker_poll_interval_seconds,
                    transient_storage_backend=system.transient_storage_backend,
                )
                worker.start()
                thread_workers.append(worker)
            else:
                raise ValueError(f"unsupported worker launch_mode={node.launch_mode}")

    time.sleep(1.0)

    running = RunningDeployment(
        planner_addr=planner_addr,
        planner_service=planner_service,
        planner_server=planner_server,
        store=store,
        cache_roots=cache_roots,
        thread_workers=thread_workers,
        process_workers=process_workers,
    )
    return running, num_classes