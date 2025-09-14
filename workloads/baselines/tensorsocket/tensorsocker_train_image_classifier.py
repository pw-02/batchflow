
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
from workloads.args import (JobConfig, TensorSocketConfig)
from workloads.baselines.tensorsocket.data.tensorsocket_sampler import  TensorSocketBatchSampler
from workloads.baselines.tensorsocket.data.tensorsocket_image_datasets import TensorSocketImageNetDataset, TensorSocketOpenImagesDataset


def cdl_train_image_classifier(
    config: JobConfig, 
    data_config: TensorSocketConfig, 
    logger: logging.Logger,
    train_logger: CSVLogger, 
    val_logger: Optional[CSVLogger],
):
    if "cifar" in config.workload_name.lower() or "imagenet" in config.workload_name.lower():
        dataset_cls = TensorSocketImageNetDataset
    elif "openimages" in config.workload_name.lower():
        dataset_cls = TensorSocketOpenImagesDataset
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

    # Train dataloader
    train_dataset = dataset_cls(
        dataset_dir=config.train_data_dir,
        total_jobs=data_config.num_jobs,
        transform=get_transform(config.workload_name, is_training=True),
        cache_host=data_config.cache_host,
        cache_port=data_config.cache_port,
        use_compression=data_config.use_compression,
        synchronized_mode=data_config.synchronized_mode,
        logger=logger,
    )
    train_dataloader = _make_dataloader(train_dataset, config, data_config, fabric, shuffle=data_config.shuffle)
    fabric.print(f"Training dataset size: {len(train_dataset)} samples, {len(train_dataloader)} batches per epoch.")

    val_dataloader = None
    if config.use_validation and config.val_data_dir:
        val_dataset = dataset_cls(
            dataset_dir=config.val_data_dir,
            total_jobs=data_config.num_jobs,
            transform=get_transform(config.workload_name, is_training=False),
            cache_host=data_config.cache_host,
            cache_port=data_config.cache_port,
            use_compression=data_config.use_compression,
            synchronized_mode=data_config.synchronized_mode,
            logger=logger,
        )
        val_dataloader = _make_dataloader(val_dataset, config, data_config, fabric, shuffle=False, drop_last=False)
        fabric.print(f"Validation dataset size: {len(val_dataset)} samples, {len(val_dataloader)} batches per epoch.")

    # Core training loop
    _train_loop_driver(
        fabric=fabric,
        model=model,
        optimizer=optimizer,
        config=config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        train_logger=train_logger,
        val_logger=val_logger,
    )

def _make_dataloader(dataset: Union[TensorSocketOpenImagesDataset, TensorSocketImageNetDataset],
                     config: JobConfig, data_config: TensorSocketConfig, fabric: Fabric, shuffle=True, drop_last=None):

    sampler = TensorSocketBatchSampler(
        data_source=dataset,
        batch_size=config.batch_size,
        job_idx=config.job_idx,
        num_jobs=data_config.num_jobs,
        drop_last=data_config.drop_last if drop_last is None else drop_last,
        shuffle=shuffle,
        seed=config.seed,
        num_workers=data_config.num_torch_workers,
        epoch=0,
    )
    dataloader = DataLoader(
        dataset=dataset,
        sampler=sampler,
        batch_size=None,  
        num_workers=data_config.num_torch_workers,
        pin_memory=config.accelerator != "cpu",
    )
    return fabric.setup_dataloaders(dataloader, move_to_device=config.accelerator != "cpu")


def _train_loop_driver(
    fabric: Fabric, model, optimizer, config: JobConfig, 
    train_dataloader: DataLoader, val_dataloader: DataLoader, 
    train_logger: CSVLogger, val_logger: CSVLogger
):
    global_step, current_epoch = 0, 0
    train_start_time = time.perf_counter()
    should_stop = False
    max_time, max_steps, max_epochs = config.max_training_time_sec, config.max_training_steps, config.max_epochs
    sim_time = config.sim_gpu_time if config.simulation_mode else None
    best_val_acc = None

    while not should_stop:
        if isinstance(train_dataloader.sampler, TensorSocketBatchSampler):
            train_dataloader.sampler.set_epoch(current_epoch)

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
            global_step_count=global_step,
            max_steps=max_steps,
            max_training_time=max_time,
            sim_time=sim_time,
        )

        if config.use_validation and val_dataloader is not None:
            val_acc = validate_loop(
                fabric=fabric,
                job_id=config.job_id,
                val_dataloader=val_dataloader,
                model=model,
                criterion=nn.CrossEntropyLoss(),
                val_logger=val_logger,
                current_epoch=current_epoch,
                global_step_count=global_step,
                sim_time=sim_time,
            )
            if val_acc is not None and (best_val_acc is None or val_acc > best_val_acc):
                best_val_acc = val_acc
                save_checkpoint(fabric, model, optimizer, current_epoch, global_step, config.checkpoint_root, is_best=True)

        if fabric.global_rank == 0 and config.save_checkpoints and config.checkpoint_root:
            if config.checkpoint_frequency and current_epoch % config.checkpoint_frequency == 0:
                save_checkpoint(fabric, model, optimizer, current_epoch, global_step, config.checkpoint_root)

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


# ----------------------------------------------------
# Training Loop
# ----------------------------------------------------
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
        elapsed = time.perf_counter() - train_start_time

        if first_step_completed_time is None:
            first_step_completed_time = time.perf_counter()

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
            f" fetch:{metrics['fetch_time_s']:.2f}s |"
            f" transform:{metrics['transform_time_s']:.2f}s |"
            f" gpu:{metrics['gpu_time_s']:.2f}s |"
            f" delay:{metrics['wait_for_data_time_s']:.2f}s |"
            f" elapsed:{metrics['elapsed_time_s']:.2f}s |"
            f" hit:{metrics['cache_hit']} |"
            f" poll:{metrics['cache_polling_time']:.2f}s |"
            f"batches/s:{(global_step_count - 1) / time_since_first_step if time_since_first_step > 0 else 0:.2f}"
        )

        if (max_training_time and elapsed >= max_training_time) or (max_steps and global_step_count >= max_steps):
            break
        last_step_time = time.perf_counter()

    return global_step_count


def validate_loop(
    fabric: Fabric,
    job_id: str,
    val_dataloader: DataLoader,
    model: nn.Module,
    criterion: nn.Module,
    val_logger: CSVLogger,
    current_epoch: int,
    global_step_count: int,
    sim_time: Optional[float] = None,   # <--- add this
):
    model.eval()
    total_loss, total_correct1, total_correct5, total_samples = 0.0, 0, 0, 0

    with torch.no_grad():
        for batch_idx, (batch, meta) in enumerate(val_dataloader, start=1):
            inputs, labels = batch

            if sim_time is not None:
                # Simulated GPU "sleep" time
                time.sleep(sim_time)
                loss = torch.tensor(0.0)
                acc = {"top1": 0.0, "top5": 0.0}
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                acc = compute_topk_accuracy(outputs, labels, topk=(1, 5))

            bs = inputs.size(0)
            total_loss += loss.item() * bs
            total_correct1 += acc["top1"] * bs
            total_correct5 += acc["top5"] * bs
            total_samples += bs

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    top1_acc = total_correct1 / total_samples if total_samples > 0 else 0.0
    top5_acc = total_correct5 / total_samples if total_samples > 0 else 0.0

    metrics = OrderedDict(
        {
            "job_id": job_id,
            "epoch": current_epoch,
            "val_loss": avg_loss,
            "val_top1_acc": top1_acc,
            "val_top5_acc": top5_acc,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
    )
    val_logger.log_metrics(metrics, step=global_step_count)

    fabric.print(f"[VAL] Epoch:{current_epoch} | loss:{avg_loss:.4f} | "
                 f"top1:{top1_acc:.3f} | top5:{top5_acc:.3f}")
    return top1_acc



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


def get_transform(dataset_name: str, is_training: bool = True):
    name = dataset_name.lower()
    if "imagenet" in name:
        return T.Compose([
            T.Resize(256),
            T.RandomResizedCrop(224) if is_training else T.CenterCrop(224),
            T.RandomHorizontalFlip() if is_training else T.Lambda(lambda x: x),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1) if is_training else T.Lambda(lambda x: x),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    elif "cifar10" in name:
        return T.Compose([
            T.Resize((32, 32)),
            T.RandomHorizontalFlip() if is_training else T.Lambda(lambda x: x),
            T.RandomCrop(32, padding=4) if is_training else T.Lambda(lambda x: x),
            T.ToTensor(),
            T.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2470, 0.2435, 0.2616]),
        ])
    elif "openimages" in name:
        return T.Compose([
            T.Resize(256),
            T.RandomResizedCrop(224) if is_training else T.CenterCrop(224),
            T.RandomHorizontalFlip() if is_training else T.Lambda(lambda x: x),
            T.RandomGrayscale(p=0.2) if is_training else T.Lambda(lambda x: x),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)) if is_training else T.Lambda(lambda x: x),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        raise ValueError(f"No transform defined for dataset: {dataset_name}")

    
    

def save_checkpoint(
    fabric: Fabric, model: nn.Module, optimizer, epoch: int, global_step: int, checkpoint_root: str, is_best: bool = False
):
    os.makedirs(checkpoint_root, exist_ok=True)
    ckpt_name = "best.pt" if is_best else f"epoch_{epoch:03d}.pt"
    ckpt_path = os.path.join(checkpoint_root, ckpt_name)

    # Fabric-friendly save
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    fabric.save(ckpt_path, state)
    fabric.print(f"✅ Saved checkpoint: {ckpt_path}")
