import os
import logging
from time import time
import hydra
from omegaconf import DictConfig
from lightning.fabric.loggers import CSVLogger
from lightning.pytorch.core.saving import save_hparams_to_yaml

from workloads.baselines.coordl.cdl_train_image_classifier import cdl_train_image_classifier
from workloads.baselines.coordl.cdl_finetune_retrieval import cdl_finetune_retrieval
from workloads.baselines.tensorsocket.tensorsocket_train_image_classifier import ts_train_image_classifier  
from workloads.baselines.tensorsocket.ts_finetune_retrieval import ts_finetune_retrieval  
from workloads.args import (
    JobConfig,
    CoorDLConfig,
    TensorSocketConfig,
    TorchConfig,
    BatchFlowConfig
)
from workloads.baselines.torch_dataloader.torch_train_image_classifier import torch_train_image_classifier
from workloads.baselines.torch_dataloader.torch_finetune_retrieval import torch_finetune_retrieval
from workloads.baselines.batchflow.batchflow_train_image_classifier import batchflow_train_image_classifier



def setup_logging(
    log_to_file: bool = False,
    log_file: str = "train.log",
    level: int = logging.INFO
) -> logging.Logger:
    """Configure logging to console and optionally file."""
    handlers = [logging.StreamHandler()]  # always log to console

    if log_to_file:
        handlers.append(logging.FileHandler(log_file))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )
    return logging.getLogger("trainer")



def setup_loggers(cfg: DictConfig, job_cfg: JobConfig):
    """Set up train/val CSV loggers + save hyperparams."""
    os.makedirs(job_cfg.log_dir, exist_ok=True)

    train_logger = CSVLogger(
        root_dir=job_cfg.log_dir,
        name="train",
        prefix="",
        flush_logs_every_n_steps=job_cfg.log_interval,
    )
    val_logger = CSVLogger(
        root_dir=job_cfg.log_dir,
        name="val",
        prefix="",
        flush_logs_every_n_steps=job_cfg.log_interval,
    )

    # Save full Hydra config for reproducibility
    save_hparams_to_yaml(os.path.join(job_cfg.log_dir, "hparams.yaml"), cfg)

    return train_logger, val_logger


@hydra.main(version_base=None, config_path="./conf", config_name="config")
def main(cfg: DictConfig):
    """Hydra entrypoint for training jobs."""
    logger = setup_logging(log_file="train.log", level=logging.INFO)
    logger.info("Starting training job")

    # Build JobConfig from Hydra cfg
    job_config = JobConfig(
        workload_name=cfg.workload.name,
        job_id=cfg.workload.job_id,
        job_idx=cfg.workload.job_idx,
        accelerator=cfg.accelerator,
        devices=cfg.devices,
        model_name=cfg.workload.model_name,
        dataloader_name=cfg.dataloader.name,
        train_data_dir=cfg.workload.train_data_path,
        val_data_dir=cfg.workload.val_data_path,
        batch_size=cfg.workload.batch_size,
        learning_rate=cfg.workload.learning_rate,
        simulation_mode=cfg.simulation_mode,
        weight_decay=cfg.workload.weight_decay,
        use_validation=cfg.workload.use_validation,
        num_classes=cfg.workload.num_classes,
        seed=cfg.workload.seed,
        sim_gpu_time=cfg.workload.sim_gpu_time,
        max_training_time_sec=cfg.workload.max_training_time_sec,
        max_training_steps=cfg.workload.max_training_steps,
        max_epochs=cfg.workload.max_epochs,
        precision=cfg.workload.precision,
        log_dir=cfg.log_dir,
        log_interval=cfg.log_interval,
        save_checkpoints =cfg.workload.save_checkpoints,
        checkpoint_frequency=cfg.workload.checkpoint_frequency,
        checkpoint_root=cfg.workload.checkpoint_dir,
    )
    if job_config.dataloader_name == "tensorsocket":
        data_config = TensorSocketConfig(
            name=cfg.dataloader.name,
            is_producer=cfg.dataloader.is_producer,
            producer_port=cfg.dataloader.producer_port,
            producer_ack_port=cfg.dataloader.producer_ackport,
            producer_heartports=cfg.dataloader.producer_heartports,
            producer_batch_size=cfg.dataloader.producer_batch_size,

            consumer_port=cfg.dataloader.consumer_port,
            consumer_ack_port=cfg.dataloader.consumer_ackport,
            consumer_max_buffer_size=cfg.dataloader.consumer_maxbuffersize,

            shuffle=cfg.dataloader.shuffle,
            drop_last=cfg.dataloader.drop_last,
            num_torch_workers=cfg.dataloader.num_torch_workers
        )
        train_logger, val_logger = setup_loggers(cfg, job_config)
        if job_config.workload_name == "imagenet" or job_config.workload_name == "cifar10" or job_config.workload_name == "openimages":
            ts_train_image_classifier(job_config, data_config, logger, train_logger, val_logger)
        elif job_config.workload_name == "coco":
            ts_finetune_retrieval(job_config, data_config, logger, train_logger, val_logger, config=cfg)
        else:
            raise ValueError(f"Unsupported workload {job_config.workload_name} for TensorSocket dataloader")


    elif job_config.dataloader_name == "coordl":
        data_config = CoorDLConfig(
            name=cfg.dataloader.name,
            cache_host=cfg.dataloader.cache_host,
            cache_port=cfg.dataloader.cache_port,
            synchronized_mode=cfg.dataloader.synchronized_mode,
            shuffle=cfg.dataloader.shuffle,
            drop_last=cfg.dataloader.drop_last,
            use_compression=cfg.dataloader.use_compression,
            num_torch_workers=cfg.dataloader.num_torch_workers,
            num_jobs=cfg.dataloader.num_jobs,
        )
        # loggers
        train_logger, val_logger = setup_loggers(cfg, job_config)

        # Workload dispatch
        if job_config.workload_name == "imagenet" or job_config.workload_name == "cifar10" or job_config.workload_name == "openimages":
            cdl_train_image_classifier(job_config, data_config, logger, train_logger, val_logger)
        elif job_config.workload_name == "coco":
            cdl_finetune_retrieval(job_config, data_config, logger, train_logger, val_logger, config=cfg)
        else:
            raise ValueError(f"Unsupported workload {job_config.workload_name} for CoorDL dataloader")

    elif job_config.dataloader_name == "torch":
        data_config = TorchConfig(
            name=cfg.dataloader.name,
            shuffle=cfg.dataloader.shuffle,
            drop_last=cfg.dataloader.drop_last,
            num_workers=cfg.dataloader.num_torch_workers ,
        )
        train_logger, val_logger = setup_loggers(cfg, job_config)

        if job_config.workload_name == "imagenet" or job_config.workload_name == "cifar10" or job_config.workload_name == "openimages":
            print("training image classifier with torch dataloader")
            torch_train_image_classifier(job_config, data_config, logger, train_logger, val_logger)

        elif "coco" in job_config.workload_name:
            torch_finetune_retrieval(job_config, data_config, logger, train_logger, config=cfg)
    elif job_config.dataloader_name == "batchflow-tf":

        raise ValueError("BatchFlow-tf dataloader not implemented yet")
    elif job_config.dataloader_name == "batchflow":

        data_config = BatchFlowConfig(
            name=cfg.dataloader.name,
            cache_host=cfg.dataloader.cache_host,
            cache_port=cfg.dataloader.cache_port,
            dispatcher_host=cfg.dataloader.dispatcher_host,
            dispatcher_port=cfg.dataloader.dispatcher_port,
            ssl_enabled=cfg.dataloader.ssl_enabled,
            use_compression=cfg.dataloader.use_compression,
            num_workers=cfg.dataloader.num_torch_workers,
           
        )
        train_logger, val_logger = setup_loggers(cfg, job_config)

        if job_config.workload_name == "imagenet" or job_config.workload_name == "cifar10" or job_config.workload_name == "openimages":
            batchflow_train_image_classifier(job_config, data_config, logger, train_logger, val_logger)


    else:
        raise ValueError(f"Invalid dataloader name: {job_config.dataloader_name}")


if __name__ == "__main__":
    main()
