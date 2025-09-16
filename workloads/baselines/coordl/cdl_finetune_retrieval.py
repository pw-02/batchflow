import logging
from typing import Optional
from lightning.fabric.loggers import CSVLogger
from lightning_fabric import Fabric, seed_everything
from workloads.args import (JobConfig,CoorDLConfig)
from workloads.models.albef.model import albef_model_for_retrieval
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from workloads.models.albef.utils import  (
    add_weight_decay,
    get_rank,
    get_world_size,
    init_distributed_mode,
    is_dist_avail_and_initialized,
    is_main_process,
)

def cdl_finetune_retrieval(
    job_config: JobConfig,
    data_config: CoorDLConfig, 
    logger: logging.Logger,
    train_logger: CSVLogger, 
    val_logger: Optional[CSVLogger],
    config: dict,
):
        
    if job_config.simulation_mode:
        job_config.accelerator = "cpu"
    fabric = Fabric(accelerator=job_config.accelerator, devices=job_config.devices, precision=job_config.precision)

    if job_config.seed is not None:
        seed_everything(job_config.seed)
    
    model = albef_model_for_retrieval(config, pretrained=True)
    optimizer_params = add_weight_decay(model,job_config.weight_decay)
    optimizer = AdamW(optimizer_params, lr=job_config.learning_rate)
    model, optimizer = fabric.setup(model, optimizer)

    step_size = config.workload["step_size"]
    warmup_steps = config.workload["warmup_steps"]
    warmup_iterations = warmup_steps * step_size

    


