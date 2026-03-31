from __future__ import annotations

import logging

from batchflow.deployment.runtime_handles import RemoteHandle

LOGGER = logging.getLogger("batchflow.deployment.remote_launcher")


def launch_remote_worker_via_ssh(
    *,
    node_name: str,
    host: str,
    ssh_user: str | None,
    ssh_port: int,
    ssh_key_path: str | None,
    command: str,
) -> RemoteHandle:
    LOGGER.info(
        "ssh launch requested node=%s host=%s user=%s port=%s command=%s",
        node_name,
        host,
        ssh_user,
        ssh_port,
        command,
    )
    return RemoteHandle(
        name=node_name,
        metadata={
            "launcher": "ssh",
            "host": host,
            "ssh_user": ssh_user,
            "ssh_port": ssh_port,
            "ssh_key_path": ssh_key_path,
            "command": command,
        },
    )


def launch_remote_worker_via_slurm(
    *,
    node_name: str,
    command: str,
    partition: str | None,
    account: str | None,
    time_limit: str | None,
) -> RemoteHandle:
    LOGGER.info(
        "slurm launch requested node=%s partition=%s account=%s time_limit=%s command=%s",
        node_name,
        partition,
        account,
        time_limit,
        command,
    )
    return RemoteHandle(
        name=node_name,
        metadata={
            "launcher": "slurm",
            "partition": partition,
            "account": account,
            "time_limit": time_limit,
            "command": command,
        },
    )


def launch_remote_worker_via_k8s(
    *,
    node_name: str,
    namespace: str | None,
    image: str | None,
    command: str,
) -> RemoteHandle:
    LOGGER.info(
        "k8s launch requested node=%s namespace=%s image=%s command=%s",
        node_name,
        namespace,
        image,
        command,
    )
    return RemoteHandle(
        name=node_name,
        metadata={
            "launcher": "k8s",
            "namespace": namespace,
            "image": image,
            "command": command,
        },
    )