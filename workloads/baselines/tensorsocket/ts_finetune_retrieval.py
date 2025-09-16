from collections import OrderedDict
from datetime import datetime, timezone
import logging
import time
from typing import List, Optional, Tuple

from lightning.fabric.loggers import CSVLogger
from lightning_fabric import Fabric, seed_everything
from workloads.args import (JobConfig,TensorSocketConfig)
from workloads.baselines.tensorsocket.consumer import TensorConsumer
from workloads.baselines.tensorsocket.producer import TensorProducer
from workloads.models.albef.data.transforms import testing_image_transform
from workloads.models.albef.model import albef_model_for_retrieval
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch import Tensor
import torch
import torch.nn as nn
import torch.optim as optim

from workloads.baselines.tensorsocket.data.tensorsocket_retrieval_dataset import TSRetrievalTrainingDataset
from workloads.baselines.tensorsocket.data.tensorsocket_sampler import TensorSocketBatchSampler

from workloads.models.albef.utils import  (
    add_weight_decay,
)
from workloads.models.albef.data.transforms import (
    ALBEFTextTransform,
    testing_image_transform,
    training_image_transform,
)

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def ts_finetune_retrieval(
    job_config: JobConfig,
    data_config: TensorSocketConfig, 
    logger: logging.Logger,
    train_logger: CSVLogger, 
    val_logger: Optional[CSVLogger],
    config: dict,
):
        
    if job_config.simulation_mode:
        job_config.accelerator = "cpu"
    if data_config.is_producer:
        job_config.accelerator = "cpu"  # force CPU for producer
    fabric = Fabric(accelerator=job_config.accelerator, devices=job_config.devices, precision=job_config.precision)

    if job_config.seed is not None:
        seed_everything(job_config.seed)
    
    model = albef_model_for_retrieval(config, pretrained=True)
    total, trainable = count_parameters(model)
    fabric.print(f"Number of total parameters: {total:,}")
    fabric.print(f"Number of trainable parameters: {trainable:,}")

    optimizer_params = add_weight_decay(model,job_config.weight_decay)
    optimizer = AdamW(optimizer_params, lr=job_config.learning_rate)
    # scheduler = CosineAnnealingWarmRestarts(
    #     optimizer, T_0=job_config.max_epochs, eta_min=job_config.min_lr
    # )
    step_size = config.workload["step_size"]
    warmup_steps = config.workload["warmup_steps"]
    warmup_iterations = warmup_steps * step_size
    
    tensorsocket_producer:TensorProducer = None
    tensorsocket_consumer:TensorConsumer = None

    if data_config.is_producer:
        logger.info("Creating TensorSocket producer...")

        train_dataset = TSRetrievalTrainingDataset(
            dataset_dir=job_config.train_data_dir,
            image_transform=training_image_transform(image_size=config.workload.vision_encoder_args["image_size"]),
            text_transform=ALBEFTextTransform(truncate=True, max_seq_len=30, add_end_token=False),
            logger=logger
        )
        train_sampler = TensorSocketBatchSampler(
            data_source=train_dataset,
            batch_size=job_config.batch_size,
            drop_last=data_config.drop_last,
            shuffle=data_config.shuffle,
            seed=job_config.seed,
            )
    
        train_dataloader = DataLoader(
            train_dataset,
            sampler=train_sampler,
            batch_size=None,
            num_workers=data_config.num_torch_workers,
            pin_memory=True)

        train_dataloader = fabric.setup_dataloaders(train_dataloader, move_to_device=False)
        fabric.print(f"Training dataset size: {len(train_dataset)} samples, {len(train_dataloader)} batches per epoch.")
        tensorsocket_producer = TensorProducer(
                data_loader=train_dataloader,
                port=data_config.producer_port,
                consumer_max_buffer_size=data_config.consumer_max_buffer_size,
                ack_port=data_config.producer_ack_port,
                producer_batch_size=data_config.producer_batch_size
                )
    else:
        model, optimizer = fabric.setup(model, optimizer)
        tensorsocket_consumer = TensorConsumer(
            port=data_config.consumer_port,
            ack_port=data_config.consumer_ack_port,
            batch_size=job_config.batch_size)

    # Core training loop
    _train_loop_driver(
        fabric=fabric,
        model=model,
        optimizer=optimizer,
        alpha=config.workload.alpha,
        config=job_config,
        tensorsocket_producer=tensorsocket_producer,
        tensorsocket_consumer=tensorsocket_consumer,
        val_dataloader=None,
        train_logger=train_logger,
        val_logger=val_logger,
    )

def _train_loop_driver(
    fabric: Fabric, model, optimizer, alpha: float, config: JobConfig,
    tensorsocket_producer: TensorProducer, tensorsocket_consumer: TensorConsumer,
    val_dataloader: DataLoader, 
    train_logger: CSVLogger, val_logger: CSVLogger):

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
            alpha=alpha,
            tensorsocket_producer=tensorsocket_producer,
            tensorsocket_consumer=tensorsocket_consumer,
            model=model,
            optimizer=optimizer,
            train_logger=train_logger,
            train_start_time=train_start_time,
            current_epoch=current_epoch,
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
    
    if isinstance(tensorsocket_producer, TensorProducer):
        tensorsocket_producer.join() #clean shutdown

    elapsed = time.perf_counter() - train_start_time
    fabric.print(f"Training finished after {elapsed:.2f} seconds.")
    train_logger.save()
    if config.use_validation and val_logger is not None:
        val_logger.save()

def tensors_are_valid(*tensors, names=None):
    names = names or [f"tensor_{i}" for i in range(len(tensors))]
    for t, name in zip(tensors, names):
        if not torch.isfinite(t).all():
            print(f"[WARNING] {name} contains NaN/Inf -> skipping batch")
            return False
        if (t.dtype in (torch.int, torch.long)) and (t < 0).any():
            print(f"[WARNING] {name} contains negative indices -> skipping batch")
            return False
    return True


def train_loop(
    fabric: Fabric,
    job_id: str,
    alpha: float,
    tensorsocket_producer: Optional[TensorProducer],
    tensorsocket_consumer: Optional[TensorConsumer],
    model: nn.Module,
    optimizer: optim.Optimizer,
    train_logger: CSVLogger,
    train_start_time: float,
    current_epoch: int,
    global_step_count: int,
    max_steps: Optional[int] = None,
    max_training_time: Optional[float] = None,
    sim_time: Optional[float] = None,
    epoch = 0
) -> int:
    
    model.train()
    total_samples, total_train_loss = 0, 0.0
    last_step_time = time.perf_counter()
    first_step_completed_time = None

    if tensorsocket_producer is not None:
        for i, _ in enumerate(tensorsocket_producer):
            #dont do anything as the producer will send the data to gpu of the consumers
            # if _ is not None:
            #     global_step_count += 1
            time.sleep(0.001)
        # return global_step_count
    



    elif tensorsocket_consumer is not None:
        for batch_idx, (batch, is_cache_hit, meta) in enumerate(tensorsocket_consumer):

            image, text, text_atts, idx = batch

            wait_for_data_time = time.perf_counter() - last_step_time
            if epoch > 0:
                alpha = alpha
            else:
                alpha = alpha * min(1, batch_idx / len(tensorsocket_consumer))
            
            gpu_start = time.perf_counter()
            if sim_time is not None:
                time.sleep(sim_time)
                loss = torch.tensor(0.0)
                gpu_time = time.perf_counter() - gpu_start
                acc = {"top1": 0.0, "top5": 0.0}
            elif not tensors_are_valid(image, text, text_atts, idx,
                         names=["image", "text", "text_atts", "idx"]):
                time.sleep(sim_time)
                loss = torch.tensor(0.0)
                gpu_time = time.perf_counter() - gpu_start
                acc = {"top1": 0.0, "top5": 0.0}
                
            else:
                try:
                    image = image.to(fabric.device, non_blocking=True)
                    text = text.to(fabric.device)
                    text_atts = text_atts.to(fabric.device)
                    idx = idx.to(fabric.device, non_blocking=True)
                
                    loss = model(image, text, text_atts, idx, alpha, is_train=True)
                    fabric.backward(loss)
                    loss = loss.item()
                    # loss.backward()
                    optimizer.step()
                    optimizer.zero_grad()
                    if fabric.device.type == "cuda":
                        torch.cuda.synchronize()

                except Exception as e:
                    print("[WARNING] Caught NaN/Inf in loss. Skipping this batch.", job_id, batch_idx, e)
                    optimizer.zero_grad()
                    loss = torch.tensor(0.0)
                    acc = {"top1": 0.0, "top5": 0.0}
               

               
                gpu_time = time.perf_counter() - gpu_start
                acc = {"top1": 0.0, "top5": 0.0}

            bs = image.size(0)
            total_samples += bs
            total_train_loss += loss * bs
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
                "num_torch_workers": 0,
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
                "cache_hit": is_cache_hit,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_time_s": elapsed,
                "cache_length": getattr(meta, "cache_length", -1),
                "cache_polling_time":  getattr(meta, "cache_polling_time", 0.0) #time spent polling th cache

            })

            time_since_first_step = time.perf_counter() - first_step_completed_time
            train_logger.log_metrics(metrics, step=global_step_count)

            fabric.print(
                f" Job {job_id} | Epoch:{metrics['epoch']}({metrics['batch_index']}/{len(tensorsocket_consumer)}) |"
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


def text_collate_fn(batch: List[Tensor]) -> Tuple[Tensor, Tensor]:
    text = pad_sequence(batch, batch_first=True)
    text_atts = (text != 0).type(torch.long)
    return text, text_atts


