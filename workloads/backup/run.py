import os
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import hydra
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from torchvision.models import list_models as list_torchvision_models
from torchvision.models import get_model as get_torchvision_model

from lightning.fabric import Fabric, seed_everything
from lightning.fabric.loggers import CSVLogger
from lightning.pytorch.core.saving import save_hparams_to_yaml


from batchflow.client.bf_torch_image_s3dataset import BatchFlowTorchDataset
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc

# from batchflow.client.batchflow_torch import BatchFlowTorchDataset
from batchflow.backup.batchflow_client import BatchFlowClient
from baselines.coordl.coordl_dataset import CoorDLDataset
from baselines.coordl.coordl_sampler import CoorDLBatchSampler
from workloads.args import (
    BatchFlowConfig,
    FullConfig,
    JobConfig,
    CoorDLConfig,
    TorchConfig,
)
from baselines.torch_dataloader.torch_s3_dataset import TorchS3Dataset
from baselines.torch_dataloader.torch_s3_sampler import TorchS3BatchSampler
# from models.albef.model import albef_model_for_retrieval
from baselines.tensorsocket.tensorsocket_imagenet_dataset import TensorSocketImageNetDataset
from baselines.tensorsocket.tensorsocket_sampler import TensorSocketSampler
from baselines.tensorsocket.consumer import TensorConsumer
import logging

logger = logging.getLogger(__name__)

def setup_logging(log_file: str = "train.log", level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(),           # console
            logging.FileHandler(log_file)      # file
        ]
    )
    return logging.getLogger("trainer")


def run_training_job(config: FullConfig, train_logger: CSVLogger, val_logger: CSVLogger):
    # Set up Fabric
    if config.simulation_mode:
        config.accelerator = "cpu"

    fabric = Fabric(accelerator=config.accelerator, devices=config.devices,precision=config.job.precision)

    if config.job.seed is not None:
        seed_everything(config.job.seed)

    # Model and optimizer
    model = get_model(model_arch=config.job.model_name, num_classes=config.job.num_classes, pretrained=False)
    optimizer = optim.Adam(model.parameters(), lr=config.job.learning_rate)
    model, optimizer = fabric.setup(model, optimizer)

    # Dataloader selection
    bf_client: Optional[BatchFlowClient] = None
    try:
        if config.dataloader.name == "batchflow":
            bf_client = BatchFlowClient(
                dispatcher_host=config.dataloader.dispatcher_host,
                dispatcher_port=config.dataloader.dispatcher_port,
            )
            train_dataloader = setup_batchflow_dataloader(config, bf_client, logger)
        elif config.dataloader.name == "coordl":
            train_dataloader = setup_coordl_dataloader(config, fabric)
        elif config.dataloader.name == "torch":
            train_dataloader = setup_torch_dataloader(config, fabric)
        elif config.dataloader.name == "tensorsocket":
            if config.dataloader.is_producer:
                fabric.print("Creating TensorSocket producer..")
                train_dataloader = setup_tensor_socket_dataloader(config, fabric)
            else:
                train_dataloader = TensorConsumer(
                    port=config.dataloader.consumer_port,
                    ack_port=config.dataloader.consumer_ackport,
                    batch_size=config.job.batch_size)
        else:
            raise ValueError(f"Invalid dataloader name: {config.dataloader.name}")
        
        if not isinstance(train_dataloader, TensorConsumer):
            train_dataloader = fabric.setup_dataloaders(train_dataloader, move_to_device=config.accelerator != "cpu")
        
        # Train loop metadata
        global_step = 0
        current_epoch = 0
        train_start_time = time.perf_counter()
        should_stop = False

        max_time = config.job.max_training_time_sec
        max_steps = config.job.max_training_steps
        max_epochs = config.job.max_epochs
        sim_time = config.job.sim_gpu_time if config.simulation_mode else None

        while not should_stop:
            if isinstance(train_dataloader.sampler, (CoorDLBatchSampler)):
                train_dataloader.sampler.set_epoch(current_epoch)
            current_epoch += 1
            global_step = train_loop(
            fabric=fabric,
            job_id=config.job.job_id,
            train_dataloader=train_dataloader,
            model=model,
            optimizer=optimizer,
            criterion=nn.CrossEntropyLoss(),
            train_logger=train_logger,
            train_start_time=train_start_time,
            current_epoch=current_epoch,
            global_step_count=global_step,
            max_steps=max_steps,
            max_training_time=max_time,
            sim_time=sim_time,
            bf_client=bf_client
        )

            # Exit conditions
            if max_steps is not None and global_step >= max_steps:
                should_stop = True
            if max_epochs is not None and current_epoch >= max_epochs:
                should_stop = True
            if max_time is not None and (time.perf_counter() - train_start_time) >= max_time:
                should_stop = True

        elapsed = time.perf_counter() - train_start_time
        fabric.print(f"Training finished after {elapsed:.2f} seconds.")
        
        #flush rest of logs
        train_logger.save()

    finally:
        if bf_client is not None:
            try:
                bf_client.close()
            except Exception:
                pass


def train_loop(
    fabric: Fabric,
    job_id: str,
    train_dataloader: DataLoader,
    model: nn.Module,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    train_logger: CSVLogger,
    train_start_time: float,
    current_epoch: int,
    global_step_count: int,
    max_steps: Optional[int] = None,
    max_training_time: Optional[float] = None,
    sim_time: Optional[float] = None,
    bf_client: Optional[BatchFlowClient] = None
) -> int:
    
    model.train()
    total_samples = 0
    total_train_loss = 0.0
    last_step_time  = time.perf_counter()

    first_step_completed_time = None

    for batch_idx, (batch, meta) in enumerate(train_dataloader, start=1):
        inputs, labels = batch
        
        # Time between end of last step and when we got the next batch
        wait_for_data_time = time.perf_counter() - last_step_time 
        # if fabric.device.type == "cuda":
        #     torch.cuda.synchronize()
        
        gpu_start = time.perf_counter()
        if sim_time is not None:
            time.sleep(sim_time)
            loss = torch.tensor(0.0)
            gpu_time = time.perf_counter() - gpu_start
            acc = {"top1": 0.0, "top5": 0.0}

        else:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            fabric.backward(loss)
            optimizer.step()
            if fabric.device.type == "cuda":
                torch.cuda.synchronize()
            gpu_time = time.perf_counter() - gpu_start
            acc = compute_topk_accuracy(outputs, labels, topk=(1, 5))
        
        bs = inputs.size(0)
        total_samples += bs
        total_train_loss += loss.item() * bs
        avg_loss = total_train_loss / total_samples
        global_step_count += 1
        elapsed = time.perf_counter() - train_start_time

        if first_step_completed_time is None:
            first_step_completed_time = time.perf_counter()

        metrics = OrderedDict(

            {   "job_id": job_id,
                "epoch": current_epoch,
                "batch_id": getattr(meta, "batch_id", -1),
                "num_torch_workers": getattr(train_dataloader, "num_workers", 0),
                "device": fabric.global_rank,
                "batch_index": batch_idx,
                "batch_size": bs,
                "iteration_time_s": time.perf_counter() - last_step_time,
                "wait_for_data_time_s": wait_for_data_time,
                "gpu_time_s": gpu_time,
                "train_loss": avg_loss,
                "top1_acc": acc["top1"],
                "top5_acc": acc["top5"],
                "fetch_time_s": getattr(meta, "fetch_time", 0.0),
                "transform_time_s": getattr(meta, "transform_time", 0.0),
                "grpc_overhead_s": getattr(meta, "grpc_overhead", 0.0),
                "total_dataload_time_s": getattr(meta, "total_time", 0.0),
                "cache_hit": int(getattr(meta, "cache_hit", 0)),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_time_s": elapsed,
                "cache_length": getattr(meta, "cache_length", -1),
                "cache_polling_time":  getattr(meta, "cache_polling_time", 0.0) #time spent polling th cache

            }
        )

        time_since_first_step = time.perf_counter() - first_step_completed_time

        train_logger.log_metrics(metrics, step=global_step_count)
        fabric.print(
            f" Job {job_id} | Epoch:{metrics['epoch']}({metrics['batch_index']}/{len(train_dataloader)}) |"
            # f" Batch:{metrics['batch_id']} |"
            f" fetch:{metrics['fetch_time_s']:.2f}s |"
            f" transform:{metrics['transform_time_s']:.2f}s |"
            f" gpu:{metrics['gpu_time_s']:.2f}s |"
            # f" iter:{metrics['iteration_time_s']:.2f}s |"
            f" delay:{metrics['wait_for_data_time_s']:.2f}s |"
            f" elapsed:{metrics['elapsed_time_s']:.2f}s |"
            f" hit:{metrics['cache_hit']} |"
            f" poll:{metrics['cache_polling_time']:.2f}s |"
            # f" grpc:{metrics['grpc_overhead_s']:.2f}s |"
            f" batches/s:{(global_step_count - 1) / time_since_first_step if time_since_first_step > 0 else 0:.2f} |"
         )
        if bf_client:
            bf_client.report_training_metrics(
                wait_for_data_time=metrics['wait_for_data_time_s'],
                gpu_processing_time=metrics['gpu_time_s'])

        if (max_training_time and elapsed >= max_training_time) or ( max_steps and global_step_count >= max_steps):
            break

        last_step_time  = time.perf_counter()
    return global_step_count


def compute_topk_accuracy(
    outputs: torch.Tensor, targets: torch.Tensor, topk: Tuple[int, ...] = (1, 5)
) -> Dict[str, float]:
    """
    Computes the top-k accuracy for the specified values of k.
    Returns a dict like {'top1': ..., 'top5': ...}
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = targets.size(0)

        _, pred = outputs.topk(maxk, dim=1, largest=True, sorted=True)
        pred = pred.t()  # [maxk, batch_size]
        correct = pred.eq(targets.view(1, -1).expand_as(pred))

        accuracies: Dict[str, float] = {}
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum().item()
            accuracies[f"top{k}"] = correct_k / batch_size
        return accuracies


def get_transform(dataset_name: str, is_training: bool = True):
    name = dataset_name.lower()

    if "imagenet" in name:
        return T.Compose(
            [
                T.Resize(256),
                T.RandomResizedCrop(224),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    elif "cifar10" in name:
        return T.Compose(
            [
                T.Resize((32, 32)),
                T.RandomHorizontalFlip(),
                T.RandomCrop(32, padding=4),
                T.ToTensor(),
                T.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
            ]
        )
    elif "openimages" in name:
        return T.Compose(
            [
                T.Resize(256),
                T.RandomResizedCrop(224),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
    else:
        raise ValueError(f"No transform defined for dataset: {dataset_name}")

def setup_torch_dataloader(config: FullConfig, fabric: Fabric) -> DataLoader:
    train_dataset = TorchS3Dataset(
        dataset_name=config.job.dataset_name,
        dataset_dir=config.job.dataset_dir,
        transform=get_transform(config.job.dataset_name),
    )
    train_sampler = TorchS3BatchSampler(
        data_source=train_dataset,
        batch_size=config.job.batch_size,
        drop_last=config.dataloader.drop_last,
        shuffle=config.dataloader.shuffle,
        seed=config.job.seed,
    )

    train_dataloader = DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=None,  # dataset yields full batches
        num_workers=config.dataloader.num_workers,
        pin_memory=config.accelerator != "cpu",
        )
    return train_dataloader
   

def setup_coordl_dataloader(config: FullConfig, fabric: Fabric):
   
     # Create iterable dataset
    train_dataset = CoorDLDataset(
        job_id=config.job.job_id,
        dataset_name=config.job.dataset_name,
        dataset_dir=config.job.dataset_dir,
        total_jobs=config.num_jobs,
        transform=get_transform(config.job.dataset_name),
        cache_host=config.dataloader.cache_host,
        cache_port=config.dataloader.cache_port,
        ssl=config.dataloader.ssl_enabled,
        use_compression=config.dataloader.use_compression,
        synchronized_mode=config.dataloader.synchronized_mode
    )
    train_sampler = CoorDLBatchSampler(
        data_source=train_dataset,
        batch_size=config.job.batch_size,
        job_idx=config.job.job_idx,
        num_jobs=config.num_jobs ,
        shuffle=config.dataloader.shuffle,
        drop_last=config.dataloader.drop_last,
        seed=config.job.seed
    )
     # Wrap in PyTorch DataLoader
    train_dataloader = DataLoader(
        dataset=train_dataset,
        sampler=train_sampler,
        batch_size=None,  # dataset yields full batches
        num_workers=config.dataloader.num_workers,
        pin_memory=config.accelerator != "cpu"
    )
    return train_dataloader


def setup_batchflow_dataloader(config: FullConfig, bf_job:BatchFlowClient, logger=None):
    train_dataset = BatchFlowTorchDataset(
        dispatcher_host=bf_job.dispatcher_host,
        dispatcher_port=bf_job.dispatcher_port,
        job_id=bf_job.job_id,
        batches_per_epoch=bf_job.get_dataset_info().num_batches,
        logger=logger
    )

    # Wrap in PyTorch DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=None,  # batchflowDataset yields full batches
        num_workers=1,
        pin_memory=config.accelerator != "cpu"
        # persistent_workers=True if config.dataloader.num_workers > 0 else False,
    )
    return train_dataloader


def setup_tensor_socket_dataloader(config: FullConfig, fabric: Fabric): 
    train_dataset = TensorSocketImageNetDataset(
        job_id=config.job.job_id,
        dataset_name=config.job.dataset_name,
        dataset_dir=config.job.dataset_dir,
        transform=get_transform(config.job.dataset_name),
    )
    tensor_socket_sampler = TensorSocketSampler(
        data_source=train_dataset,
        batch_size=config.job.batch_size,
        drop_last=config.dataloader.drop_last)
    
    train_dataloader = DataLoader(
            train_dataset,
            sampler=tensor_socket_sampler,
            batch_size=None,
            num_workers=config.dataloader.num_workers,
            pin_memory=True if config.accelerator != 'cpu' else False)
    return train_dataloader







    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=config.job.batch_size,
        num_workers=config.dataloader.num_workers,
        pin_memory=config.accelerator != "cpu",
        drop_last=config.dataloader.drop_last,
        shuffle=config.dataloader.shuffle
        )
    return train_dataloader



    

def get_model(model_arch: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    if model_arch in timm.list_models():
        model = timm.create_model(
        model_name=model_arch, pretrained=pretrained, num_classes=num_classes
        )
        num_params = sum(p.numel() for p in model.parameters())
        print(f"{model_arch} - Total Parameters: {num_params:,}")
    elif model_arch in list_torchvision_models():
        model = get_torchvision_model(name=model_arch, weights=None, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model architecture: '{model_arch}'")
    
    return model


@hydra.main(version_base=None, config_path="./conf", config_name="config")
def main(cfg: DictConfig):

    if cfg.dataloader.name == 'batchflow':
        dataloader_config = BatchFlowConfig(
            name=cfg.dataloader.name,
            cache_host=cfg.dataloader.cache_host,
            cache_port=cfg.dataloader.cache_port,
            dispatcher_host=cfg.dataloader.dispatcher_host,
            dispatcher_port=cfg.dataloader.dispatcher_port,
            ssl_enabled=cfg.dataloader.ssl_enabled,
            use_compression=cfg.dataloader.use_compression,
            num_workers=cfg.dataloader.num_torch_workers
        )
    elif cfg.dataloader.name == 'coordl':
        dataloader_config = CoorDLConfig(
            name=cfg.dataloader.name,
            cache_host=cfg.dataloader.cache_host,
            cache_port=cfg.dataloader.cache_port,
            synchronized_mode=cfg.dataloader.synchronized_mode,
            ssl_enabled=cfg.dataloader.ssl_enabled ,
            shuffle=cfg.dataloader.shuffle,
            drop_last=cfg.dataloader.drop_last,
            use_compression=cfg.dataloader.use_compression,
            num_workers=cfg.dataloader.num_torch_workers
        )
    elif cfg.dataloader.name == 'torch':
        dataloader_config = TorchConfig(
            name=cfg.dataloader.name,
            shuffle=cfg.dataloader.shuffle,
            drop_last=cfg.dataloader.drop_last,
            num_workers=cfg.dataloader.num_torch_workers
        )
    else:
        raise ValueError(f"Invalid dataloader name: {cfg.dataloader.name}")



    # Create job config
    job_config = JobConfig(
        job_id=cfg.workload.job_id,
        job_idx=cfg.workload.job_idx,
        gpu_id=cfg.workload.gpu_id,
        model_name=cfg.workload.model_name,
        dataset_name=cfg.workload.dataset_name,
        dataset_dir=cfg.workload.dataset_path,
        num_classes=cfg.workload.num_classes,
        learning_rate=cfg.workload.learning_rate,
        batch_size=cfg.workload.batch_size,
        weight_decay=cfg.workload.weight_decay,
        sim_gpu_time=cfg.workload.sim_gpu_time,
        max_training_time_sec=cfg.workload.max_training_time_sec,
        max_training_steps=cfg.workload.max_training_steps,
        max_epochs=cfg.workload.max_epochs,
        precision=cfg.workload.precision,
        seed=cfg.workload.seed
    )

    full_config = FullConfig(
    # log_dir = os.path.join(cfg.log_dir, cfg.workload.dataset_name, cfg.workload.workload_type , cfg.dataloader.name, job_config.model_name),
    log_dir = os.path.join(cfg.log_dir, f"{job_config.job_id}_{job_config.model_name}"),
    log_interval = cfg.log_interval,
    dataloader_name = cfg.dataloader.name,
    dataset_name = cfg.workload.dataset_name,
    accelerator= cfg.accelerator,
    simulation_mode = cfg.simulation_mode,
    job = job_config,
    dataloader= dataloader_config,
    devices = cfg.devices,
    num_jobs = cfg.num_jobs,
    checkpoint_frequency= cfg.checkpoint_frequency)
    
   
    logger.info("Starting training job")
    logger.debug(f"Full config:\n{full_config}")

    train_logger = CSVLogger(root_dir=full_config.log_dir, name="train", prefix='', flush_logs_every_n_steps=full_config.log_interval)
    val_logger = CSVLogger(root_dir=full_config.log_dir, name="val", prefix='', flush_logs_every_n_steps=full_config.log_interval)
    os.makedirs(full_config.log_dir, exist_ok=True)
    save_hparams_to_yaml(os.path.join(full_config.log_dir, "hparams.yaml"), cfg)

    run_training_job(full_config, train_logger,val_logger)


if __name__ == "__main__":
    main()
