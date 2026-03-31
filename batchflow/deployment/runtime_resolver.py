from __future__ import annotations

import logging
from pathlib import Path

from batchflow.deployment.local_launcher import launch_local_worker_process
from batchflow.deployment.remote_launcher import (
    launch_remote_worker_via_k8s,
    launch_remote_worker_via_slurm,
    launch_remote_worker_via_ssh,
)
from batchflow.deployment.runtime_handles import BatchflowDeploymentHandle, RemoteHandle
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from experiments.config.types import BatchflowDeploymentConfig, BatchflowSystemConfig, JobConfig

LOGGER = logging.getLogger("batchflow.deployment.runtime_resolver")


class LocalPlannerHandle:
    def __init__(self, planner_server) -> None:
        self.planner_server = planner_server

    def stop(self) -> None:
        if self.planner_server is not None:
            self.planner_server.stop(0)


def _start_local_planner(
    *,
    deployment_config: BatchflowDeploymentConfig,
    batchflow_config: BatchflowSystemConfig,
    manifest,
):
    store = PlannerStore()

    batch_planner = RollingBatchPlanner(
        lookahead_default=batchflow_config.planner_lookahead_default,
    )

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=batchflow_config.scheduler_lookahead_candidate_window,
            reusable_reuse_threshold=batchflow_config.scheduler_reusable_reuse_threshold,
            reusable_cost_threshold=batchflow_config.scheduler_reusable_cost_threshold,
            ready_ahead_target=batchflow_config.scheduler_ready_ahead_target,
            scheduling_mode=batchflow_config.scheduler_mode,
            trainer_feedback_weight=batchflow_config.scheduling_trainer_feedback_weight,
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
        host=deployment_config.planner.host,
        port=deployment_config.planner.port,
        max_workers=batchflow_config.planner_grpc_max_workers,
    )

    return planner_service, LocalPlannerHandle(planner_server)


def resolve_batchflow_deployment(
    *,
    deployment_config: BatchflowDeploymentConfig,
    batchflow_config: BatchflowSystemConfig,
    dataset_job_config: JobConfig,
    manifest,
) -> BatchflowDeploymentHandle:
    planner_handle = None
    worker_handles = []

    if deployment_config.mode == "local_embedded":
        planner_service, planner_handle = _start_local_planner(
            deployment_config=deployment_config,
            batchflow_config=batchflow_config,
            manifest=manifest,
        )

        planner_addr = deployment_config.planner.addr

        if not deployment_config.worker_nodes:
            raise ValueError("local_embedded deployment requires worker_nodes")

        for node in deployment_config.worker_nodes:
            if node.launch_mode != "local_process":
                raise ValueError(
                    f"local_embedded requires worker launch_mode=local_process, got {node.launch_mode!r}"
                )

            for worker_idx in range(node.worker_count):
                fetch_port = node.fetch_ports_start + worker_idx
                worker_id = f"{node.name}-worker-{worker_idx}"
                cache_root = Path(node.cache_root_dir) / worker_id

                handle = launch_local_worker_process(
                    planner_addr=planner_addr,
                    worker_id=worker_id,
                    fetch_host=node.host,
                    fetch_port=fetch_port,
                    cache_root=cache_root,
                    s3_threads=batchflow_config.worker_s3_fetch_threads,
                    decode_transform_threads=batchflow_config.worker_decode_transform_threads,
                    poll_interval_seconds=batchflow_config.worker_poll_interval_seconds,
                    transient_storage_backend=batchflow_config.worker_transient_storage_backend,
                )
                worker_handles.append(handle)

        return BatchflowDeploymentHandle(
            planner_handle=planner_handle,
            worker_handles=worker_handles,
            planner_addr=planner_addr,
        )

    if deployment_config.mode == "external_existing":
        return BatchflowDeploymentHandle(
            planner_handle=None,
            worker_handles=[],
            planner_addr=deployment_config.planner.addr,
        )

    if deployment_config.mode == "remote_managed":
        if deployment_config.planner_launch_mode == "external":
            planner_handle = None
        else:
            planner_handle = RemoteHandle(
                name="planner",
                metadata={
                    "planner_launch_mode": deployment_config.planner_launch_mode,
                    "planner_addr": deployment_config.planner.addr,
                },
            )

        planner_addr = deployment_config.planner.addr

        for node in deployment_config.worker_nodes:
            for worker_idx in range(node.worker_count):
                fetch_port = node.fetch_ports_start + worker_idx
                worker_id = f"{node.name}-worker-{worker_idx}"
                command = (
                    f"python -m batchflow.worker.worker_process_entry "
                    f"--planner-addr {planner_addr} "
                    f"--worker-id {worker_id} "
                    f"--fetch-host {node.host} "
                    f"--fetch-port {fetch_port} "
                    f"--cache-root {node.cache_root_dir}/{worker_id}"
                )

                if node.launch_mode == "ssh":
                    handle = launch_remote_worker_via_ssh(
                        node_name=worker_id,
                        host=node.host,
                        ssh_user=node.ssh_user,
                        ssh_port=node.ssh_port,
                        ssh_key_path=node.ssh_key_path,
                        command=command,
                    )
                elif node.launch_mode == "slurm":
                    handle = launch_remote_worker_via_slurm(
                        node_name=worker_id,
                        command=command,
                        partition=node.slurm_partition,
                        account=node.slurm_account,
                        time_limit=node.slurm_time_limit,
                    )
                elif node.launch_mode == "k8s":
                    handle = launch_remote_worker_via_k8s(
                        node_name=worker_id,
                        namespace=node.k8s_namespace,
                        image=node.k8s_image,
                        command=command,
                    )
                elif node.launch_mode == "external":
                    handle = RemoteHandle(
                        name=worker_id,
                        metadata={
                            "launcher": "external",
                            "host": node.host,
                            "fetch_port": fetch_port,
                        },
                    )
                else:
                    raise ValueError(f"unsupported remote node launch_mode={node.launch_mode!r}")

                worker_handles.append(handle)

        return BatchflowDeploymentHandle(
            planner_handle=planner_handle,
            worker_handles=worker_handles,
            planner_addr=planner_addr,
        )

    raise ValueError(f"unsupported deployment mode={deployment_config.mode!r}")