from __future__ import annotations

from deployment.runtime_handles import RunningDeployment


def launch_remote_deployment(*, deployment, workload, system) -> tuple[RunningDeployment, int]:
    """
    Future distributed launcher.

    Intended use later:
    - planner may already be running on a remote machine
    - workers may be started via SSH, SLURM, Kubernetes, Ray, etc.
    - trainer may run on a separate node

    For now this is intentionally unimplemented so the local launcher remains
    the source of truth.
    """
    raise NotImplementedError("remote deployment launcher is not implemented yet")