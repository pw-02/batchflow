import logging
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.models import list_models as list_torchvision_models
from torchvision.models import get_model as get_torchvision_model
from lightning.fabric import Fabric, seed_everything
from lightning.fabric.loggers import CSVLogger

from batchflow.client.batchflow_client import BatchFlowClient
from batchflow.client.bf_torchdataset import BatchFlowIterableDataset
from workloads.args import BatchFlowConfig, JobConfig
from workloads.baselines.batchflow.meters import AverageMeter, RollingAverageMeter

    
def batchflow_train_image_classifier(
    config: JobConfig, 
    batchflow_cfg: BatchFlowConfig, 
    logger: logging.Logger,
    train_logger: CSVLogger, 
    val_logger: Optional[CSVLogger],
):
    bfservice_address = f"{batchflow_cfg.batchflow_host}:{batchflow_cfg.batchflow_port}"

    train_dataset = BatchFlowIterableDataset.from_server(
        server_address=bfservice_address,
        dataset_name=batchflow_cfg.dataset_name,
        dry_run=batchflow_cfg.dry_run,
        logger=logger,
    )
    
    # Create a client in the main process for reporting metrics
    bf_client = BatchFlowClient(bfservice_address)
    job_id = train_dataset.job_id
    config.job_id = job_id

    # 3) DataLoader with multiple workers; each will init its own gRPC client
    if config.simulation_mode:
        config.accelerator = "cpu"

    fabric = Fabric(accelerator=config.accelerator, devices=config.devices, precision=config.precision)
    
    if config.seed is not None:
        seed_everything(config.seed)

    model = get_model(model_arch=config.model_name, 
                      num_classes=config.num_classes, 
                      pretrained=False)
    
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    model, optimizer = fabric.setup(model, optimizer)

    train_dataloader = DataLoader(train_dataset, 
                                  num_workers=batchflow_cfg.num_local_workers, 
                                  batch_size=None,  
                                  pin_memory=config.accelerator != "cpu")
    
    train_dataloader = fabric.setup_dataloaders(train_dataloader, move_to_device=config.accelerator != "cpu")

    try:
        fabric.print(
            f"Training dataset size: {train_dataset.num_samples} samples, {len(train_dataloader)} batches per epoch."
        )
    except TypeError:
        fabric.print("Iterable dataset: size unknown.")
    
    # Training loop control
    global_step_count = 0
    train_start_time = time.perf_counter()
    current_epoch = 0
    should_stop = False

    max_time = config.max_training_time_sec
    max_steps = config.max_training_steps
    max_epochs = config.max_epochs
    sim_time = config.sim_gpu_time if config.simulation_mode else None

    while not should_stop:
        global_step_count = train_one_epoch(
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
            global_step_count=global_step_count,
            max_steps=max_steps,
            max_training_time=max_time,
            sim_time=sim_time,
        )

        if (max_steps and global_step_count >= max_steps) or \
           (max_epochs and current_epoch >= max_epochs) or \
           (max_time and (time.perf_counter() - train_start_time) >= max_time):
            should_stop = True

        current_epoch += 1

    elapsed = time.perf_counter() - train_start_time
    fabric.print(f"Training finished after {elapsed:.2f} seconds.")
    train_logger.save()

    if config.use_validation and val_logger is not None:
        val_logger.save()

    if bf_client:
        try:
            bf_client.close()
        except Exception as e:
            logger.warning(f"Failed to close BatchFlowClient: {e}")


def train_one_epoch(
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
    first_step_completed_time = None
    total_batches = 0
    step_timer = time.perf_counter()

    for batch_idx, (batch, metrics) in enumerate(train_dataloader):
        total_batches += 1
        batch_inputs, batch_labels = batch
        data_stall_time = time.perf_counter() - step_timer

        gpu_start = time.perf_counter()

        # Simulated training
        if sim_time is not None:
            time.sleep(sim_time)
            loss = torch.tensor(0.0)
            gpu_time = time.perf_counter() - gpu_start
            acc = {"top1": 0.0, "top5": 0.0}
        else:
            outputs = model(batch_inputs)
            loss = criterion(outputs, batch_labels)
            optimizer.zero_grad()
            fabric.backward(loss)
            optimizer.step()
            if fabric.device.type == "cuda":
                torch.cuda.synchronize()
            gpu_time = time.perf_counter() - gpu_start
            acc = compute_topk_accuracy(outputs, batch_labels, topk=(1, 5))


        #  # Update averages (skip first batch)
        # if batch_idx > 0:
        #     avg_gpu_time.update(gpu_time)
        #     if getattr(metrics, "cache_hit", 0):
        #         avg_stall_cache_hit.update(data_stall_time)
        #     else:
        #         avg_stall_cache_miss.update(data_stall_time)

        bs = batch_inputs.size(0)
        total_samples += bs
        total_train_loss += loss.item() * bs
        avg_loss = total_train_loss / total_samples
        global_step_count += 1


        if first_step_completed_time is None:
            first_step_completed_time = time.perf_counter()
            throughput = 0.0
        else:
            elapsed_since_first = time.perf_counter() - first_step_completed_time
            throughput = total_batches / elapsed_since_first if elapsed_since_first > 0 else 0.0

    
        # Update share metrics every x number of steps (after warm-up)
        # if batch_idx > 0 and (batch_idx % 10 == 0 or batch_idx == 1):
        #     if bf_client:
        #         bf_client.report_metrics(job_id, 
        #                                  avg_gpu_time.avg,
        #                                  avg_stall_cache_hit.avg,
        #                                  avg_stall_cache_miss.avg)

        if batch_idx > 0:
             was_cache_hit = getattr(metrics, "cache_hit", 0)
             bf_client.report_metrics(job_id, 
                                      gpu_time,
                                      data_stall_time,
                                      was_cache_hit)
             
        elapsed = time.perf_counter() - train_start_time
        report_line = OrderedDict(
              { 
                "job_id": job_id,
                "epoch": current_epoch,
                "batch_id": metrics.batch_id,
                "num_torch_workers": getattr(train_dataloader, "num_workers", 0),
                "device": fabric.global_rank,
                "batch_index": total_batches,
                "batch_size": bs,
                "iteration_time_s": time.perf_counter() - step_timer,
                "wait_for_data_time_s": data_stall_time,
                "gpu_time_s": gpu_time,
                "train_loss": avg_loss,
                "top1_acc": acc["top1"],
                "top5_acc": acc["top5"],
                "fetch_time_s": metrics.fetch_time,
                "transform_time_s": metrics.transform_time,
                "grpc_overhead_s": getattr(metrics, "grpc_overhead", 0.0),
                "total_dataload_time_s": getattr(metrics, "total_time", 0.0),
                "cache_hit": int(getattr(metrics, "cache_hit", 0)),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_time_s": elapsed,
                "cache_length": getattr(metrics, "cache_length", -1),
                "cache_polling_time":  getattr(metrics, "cache_polling_time", 0.0),  # time spent polling the cache
                "throughput_batches_per_s": throughput
            }
        )

        train_logger.log_metrics(report_line, step=global_step_count)

        fabric.print(
            f" Job {job_id} | Epoch:{report_line['epoch']}({report_line['batch_index']}/{len(train_dataloader)}) |"
            f" grpc:{report_line['grpc_overhead_s']:.2f}s |"
            f" fetch:{report_line['fetch_time_s']:.2f}s |"
            f" transform:{report_line['transform_time_s']:.2f}s |"
            f" gpu:{report_line['gpu_time_s']:.2f}s |"
            f" delay:{report_line['wait_for_data_time_s']:.2f}s |"
            f" elapsed:{report_line['elapsed_time_s']:.2f}s |"
            f" hit:{report_line['cache_hit']} |"
            f" poll:{report_line['cache_polling_time']:.2f}s |"
            f"batches/s:{throughput:.2f}"
        )
        if (max_training_time and elapsed >= max_training_time) or (max_steps and global_step_count >= max_steps):
            break
          
        step_timer = time.perf_counter()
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