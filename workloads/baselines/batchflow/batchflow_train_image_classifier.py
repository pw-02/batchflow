
import logging
import os
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models import list_models as list_torchvision_models
from torchvision.models import get_model as get_torchvision_model

from lightning.fabric import Fabric, seed_everything
from lightning.fabric.loggers import CSVLogger
from lightning.pytorch.core.saving import save_hparams_to_yaml
from batchflow.client.batchflow_torch_dataset import BatchFlowTorchDataset
from batchflow.protos import batchflow_pb2 as mbaas_pb2
from batchflow.protos import batchflow_pb2_grpc as mbaas_pb2_grpc

# from batchflow.client.batchflow_torch import BatchFlowTorchDataset
from batchflow.client.batchflow_client import BatchFlowClient
from workloads.args import (
    BatchFlowConfig,
    JobConfig)


def batchflow_train_image_classifier(
    config: JobConfig, 
    batchflow_cfg: BatchFlowConfig, 
    logger: logging.Logger,
    train_logger: CSVLogger, 
    val_logger: Optional[CSVLogger],
):
    
    if "cifar" in config.workload_name.lower() or "imagenet" in config.workload_name.lower():
        dataset_cls = BatchFlowTorchDataset  # placeholder for CoorDLCIFARDataset
    elif "openimages" in config.workload_name.lower():
        dataset_cls = BatchFlowTorchDataset
    else:
        raise ValueError(f"Unknown workload_name: {config.workload_name}")

    if config.simulation_mode:
        config.accelerator = "cpu"

    fabric = Fabric(accelerator=config.accelerator, devices=config.devices, precision=config.precision)
    
    if config.seed is not None:
        seed_everything(config.seed)

    model = get_model(model_arch=config.model_name, num_classes=config.num_classes, pretrained=False)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    model, optimizer = fabric.setup(model, optimizer)
    
    bf_client = BatchFlowClient(dispatcher_host=batchflow_cfg.dispatcher_host,dispatcher_port=batchflow_cfg.dispatcher_port)
    train_dataset = BatchFlowTorchDataset(
            dispatcher_host=bf_client.dispatcher_host,
            dispatcher_port=bf_client.dispatcher_port,
            job_id=bf_client.job_id,
            batches_per_epoch=bf_client.get_dataset_info().num_batches,
            logger=logger
        )
     # Wrap in PyTorch DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=None,  # batchflowDataset yields full batches
        num_workers=batchflow_cfg.num_workers,
        pin_memory=config.accelerator != "cpu"
        # persistent_workers=True if config.dataloader.num_workers > 0 else False,
    )

    train_dataloader = fabric.setup_dataloaders(train_dataloader, move_to_device=config.accelerator != "cpu")

    fabric.print(f"Training dataset size: {len(train_dataset)} samples, {len(train_dataloader)} batches per epoch.")

    # Core training loop
    _train_loop_driver(
        fabric=fabric,
        model=model,
        optimizer=optimizer,
        config=config,
        train_dataloader=train_dataloader,
        train_logger=train_logger,
        val_logger=val_logger,
        bf_client=bf_client
    )

    if bf_client is not None:
        try:
            bf_client.close()
        except Exception:
            pass


def _train_loop_driver(
    fabric: Fabric, model, optimizer, config: JobConfig, 
    train_dataloader: DataLoader, 
    train_logger: CSVLogger, val_logger: CSVLogger,
    bf_client: BatchFlowClient

):
    global_step, current_epoch = 0, 0
    train_start_time = time.perf_counter()
    should_stop = False
    max_time, max_steps, max_epochs = config.max_training_time_sec, config.max_training_steps, config.max_epochs
    sim_time = config.sim_gpu_time if config.simulation_mode else None
    best_val_acc = None

    while not should_stop:
        global_step = train_loop(
            fabric=fabric,
            job_id=config.job_id,
            train_dataloader=train_dataloader,
            model=model,
            optimizer=optimizer,
            criterion=nn.CrossEntropyLoss(),
            train_logger=train_logger,
            train_start_time=train_start_time,
            current_epoch=current_epoch,
            bf_client=bf_client,
            global_step_count=global_step,
            max_steps=max_steps,
            max_training_time=max_time,
            sim_time=sim_time,
        )

        if (max_steps and global_step >= max_steps) or \
           (max_epochs and current_epoch >= max_epochs) or \
           (max_time and (time.perf_counter() - train_start_time) >= max_time):
            should_stop = True

        current_epoch += 1

    elapsed = time.perf_counter() - train_start_time
    fabric.print(f"Training finished after {elapsed:.2f} seconds.")
    train_logger.save()
    if config.use_validation and val_logger is not None:
        val_logger.save()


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
    bf_client: BatchFlowClient,
    max_steps: Optional[int] = None,
    max_training_time: Optional[float] = None,
    sim_time: Optional[float] = None,
    
) -> int:
    
    model.train()
    total_samples, total_train_loss = 0, 0.0
    last_step_time = time.perf_counter()
    first_step_completed_time = None

    for batch_idx, (batch, meta) in enumerate(train_dataloader, start=1):
        inputs, labels = batch
        wait_for_data_time = time.perf_counter() - last_step_time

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

        if first_step_completed_time is None:
            first_step_completed_time = time.perf_counter()
        if bf_client:
                bf_client.report_training_metrics(
                    wait_for_data_time=[wait_for_data_time],
                    gpu_processing_time=[gpu_time])
        elapsed = time.perf_counter() - train_start_time
        metrics = OrderedDict(
              { 
                "job_id": job_id,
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
            f" grpc:{metrics['grpc_overhead_s']:.2f}s |"
            f" fetch:{metrics['fetch_time_s']:.2f}s |"
            f" transform:{metrics['transform_time_s']:.2f}s |"
            f" gpu:{metrics['gpu_time_s']:.2f}s |"
            f" delay:{metrics['wait_for_data_time_s']:.2f}s |"
            f" elapsed:{metrics['elapsed_time_s']:.2f}s |"
            f" hit:{metrics['cache_hit']} |"
            f" poll:{metrics['cache_polling_time']:.2f}s |"
            f"batches/s:{(batch_idx+1) / time_since_first_step if time_since_first_step > 0 else 0:.2f}"
        )

  

        if (max_training_time and elapsed >= max_training_time) or (max_steps and global_step_count >= max_steps):
            break
        last_step_time = time.perf_counter()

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