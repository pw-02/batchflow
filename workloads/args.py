from dataclasses import dataclass, field
from typing import Optional, Union


@dataclass
class BatchFlowConfig:
    name: str
    cache_host:str
    cache_port:int
    dispatcher_host:str
    dispatcher_port:int
    ssl_enabled:bool
    use_compression:bool
    num_workers:int

@dataclass
class CoorDLConfig:
    name: str
    cache_host:str
    cache_port:int
    synchronized_mode:bool
    ssl_enabled:bool
    shuffle:bool
    drop_last:bool
    use_compression:bool
    num_workers:int

@dataclass
class TorchConfig:
    name: str
    shuffle:bool
    drop_last:bool
    num_workers:int

@dataclass
class JobConfig:
    job_id: str
    job_idx: int #for multiple jobs
    gpu_id: int
    model_name:str
    dataset_name:str
    dataset_dir:str
    num_classes:int
    learning_rate: float
    batch_size: int
    seed: int = None
    weight_decay: Optional[float] = None
    sim_gpu_time: Optional[float] = None
    max_training_time_sec: Optional[float] = None
    max_training_steps: Optional[float] = None
    max_epochs: Optional[int] = None
    precision: Optional[str] = None

@dataclass
class FullConfig:
    log_dir: str
    log_interval: int
    dataloader_name: str
    dataset_name: str
    accelerator: str
    simulation_mode: bool
    job: JobConfig
    devices: int
    dataloader: Optional[Union[BatchFlowConfig, CoorDLConfig]]
    num_jobs: int = 1
    checkpoint_frequency: Optional[int] = None
    
    # add other fields as needed
