from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


ComputeMode = Literal["simulated", "real_model"]
SystemName = Literal["pytorch", "batchflow", "batchflow_static", "batchflow_dynamic"]


@dataclass(frozen=True)
class JobSpec:
    """
    Shared job specification for both single-job and multi-job experiments.

    compute_mode:
    - "simulated": use simulated compute time
    - "real_model": run an actual model forward/backward step
    """
    job_name: str
    system: SystemName
    compute_mode: ComputeMode = "simulated"

    # Used when compute_mode == "simulated"
    simulated_compute_time_s: float = 0.0
    
    # Used when compute_mode == "real_model"
    model_name: str = "tiny"
    pretrained: bool = False