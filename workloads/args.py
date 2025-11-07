from dataclasses import dataclass, field
from typing import Optional, Union

@dataclass
class BatchFlowConfig:
    name: str
    # cache_host:str
    # cache_port:int
    dataset_name:str
    batchflow_host:str
    batchflow_port:int
    num_local_workers:int
    dry_run:bool = False


@dataclass
class CoorDLConfig:
    name: str
    cache_host:str
    cache_port:int
    synchronized_mode:bool
    shuffle:bool
    drop_last:bool
    use_compression:bool
    num_torch_workers:int
    num_jobs: int = 1

@dataclass
class TensorSocketConfig:
    name: str
    is_producer:bool
    producer_port:int
    producer_ack_port:int
    producer_heartports:list[int]
    producer_batch_size: int

    consumer_port:int
    consumer_max_buffer_size:int
    consumer_ack_port:int

    shuffle:bool
    drop_last:bool
    num_torch_workers:int

@dataclass
class TorchConfig:
    name: str
    shuffle:bool
    drop_last:bool
    num_workers:int



@dataclass
class AlbefConfig:
    job_id: str
    job_idx: int  # for idx in multiple multi-job runs
    accelerator: str
    # gpu_id: int
    devices: int
    model_name: str
    workload_name: str
    dataloader_name: str
    train_data_dir: str
    val_data_dir: str
    learning_rate: float
    batch_size: int
    simulation_mode: bool
    use_validation : bool
    num_classes: int

    seed: Optional[int] = None
    weight_decay: Optional[float] = None
    sim_gpu_time: Optional[float] = None
    max_training_time_sec: Optional[float] = None
    max_training_steps: Optional[float] = None
    max_epochs: Optional[int] = None
    precision: Optional[str] = None
    log_dir: Optional[str] = None
    log_interval: int = 10
    save_checkpoints: bool = False
    checkpoint_frequency: Optional[int] = None
    checkpoint_root: str = "checkpoints"





@dataclass
class JobConfig:
    job_id: str
    job_idx: int  # for idx in multiple multi-job runs
    accelerator: str
    # gpu_id: int
    devices: int
    model_name: str
    workload_name: str
    dataloader_name: str
    train_data_dir: str
    val_data_dir: str
    learning_rate: float
    batch_size: int
    simulation_mode: bool
    use_validation : bool
    num_classes: int

    seed: Optional[int] = None
    weight_decay: Optional[float] = None
    sim_gpu_time: Optional[float] = None
    max_training_time_sec: Optional[float] = None
    max_training_steps: Optional[float] = None
    max_epochs: Optional[int] = None
    precision: Optional[str] = None
    log_dir: Optional[str] = None
    log_interval: int = 10
    save_checkpoints: bool = False
    checkpoint_frequency: Optional[int] = None
    checkpoint_root: str = "checkpoints"
