# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import datetime
import logging
import os
import random
import time
from typing import Optional

import hydra
from omegaconf import DictConfig
import ruamel.yaml as yaml
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from albefdata.retrieval_datamodule import RetrievalDataModule
from batchflow.client.batchflow_client import BatchFlowClient
from model import albef_model_for_retrieval
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from utils import (
    add_weight_decay,
    get_rank,
    get_world_size,
    init_distributed_mode,
    is_dist_avail_and_initialized,
    is_main_process,
)
from workloads.args import BatchFlowConfig, CoorDLConfig, JobConfig, TorchConfig, FullConfig
from lightning.fabric import Fabric, seed_everything
from lightning.fabric.loggers import CSVLogger
from lightning.pytorch.core.saving import save_hparams_to_yaml

logger = logging.getLogger(__name__)

def train(model, datamodule, args, device):
    model.train()

    model_without_ddp = model.module if is_dist_avail_and_initialized() else model

    optimizer_params = add_weight_decay(model, args["weight_decay"])
    optimizer = AdamW(optimizer_params, lr=args["lr"])
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=args["max_epochs"], eta_min=args["min_lr"]
    )

    step_size = args["step_size"]
    warmup_steps = args["warmup_steps"]
    warmup_iterations = warmup_steps * step_size

    data_loader = datamodule.train_dataloader(
        is_distributed=is_dist_avail_and_initialized(),
        num_tasks=get_world_size(),
        global_rank=get_rank(),
    )

    start_time = time.time()

    for epoch in range(args["max_epochs"]):
        if epoch > 0:
            scheduler.step(epoch + warmup_steps)

        for batch, (image, text, text_atts, idx) in enumerate(data_loader):
            if epoch > 0:
                alpha = args["alpha"]
            else:
                alpha = args["alpha"] * min(1, batch / len(data_loader))

            image = image.to(device, non_blocking=True)
            text = text.to(device)
            text_atts = text_atts.to(device)
            idx = idx.to(device, non_blocking=True)
            loss = model(image, text, text_atts, idx, alpha, is_train=True)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if epoch == 0 and batch % step_size == 0 and batch <= warmup_iterations:
                scheduler.step(batch // step_size)

            if batch % args["log_every_n_steps"] == 0:
                total_time = time.time() - start_time
                time_str = "time {},".format(
                    datetime.timedelta(seconds=int(total_time))
                )
                epoch_str = "epoch {}/{},".format(epoch, args["max_epochs"])
                batch_str = "batch {}/{},".format(batch, len(data_loader))
                loss_str = "loss {}".format(loss.item())
                print(time_str, epoch_str, batch_str, loss_str)

        if is_main_process():
            save_obj = {
                "model": model_without_ddp.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": scheduler.state_dict(),
                "epoch": epoch,
            }
            torch.save(
                save_obj,
                os.path.join(
                    args["checkpoint_root"], "retrieval_checkpoint_%02d.pt" % epoch
                ),
            )

        if is_dist_avail_and_initialized():
            dist.barrier()
            torch.cuda.empty_cache()


@torch.no_grad()
def encode_text(model, text_dataloader, device):
    text_embeds = []
    text_feats = []
    text_atts = []
    for text, text_att in text_dataloader:
        text = text.to(device)
        text_att = text_att.to(device)
        text_embed, text_feat = model(
            text=text, text_atts=text_att, input_type="text", is_train=False
        )
        text_embeds.append(text_embed)
        text_feats.append(text_feat)
        text_atts.append(text_att)
    text_embeds = torch.cat(text_embeds, dim=0)
    text_feats = torch.cat(text_feats, dim=0)
    text_atts = torch.cat(text_atts, dim=0)
    return text_embeds, text_feats, text_atts


@torch.no_grad()
def encode_image(model, image_dataloader, device):
    image_embeds = []
    image_feats = []
    for image in image_dataloader:
        image = image.to(device)
        image_embed, image_feat = model(image=image, input_type="image", is_train=False)
        image_embeds.append(image_embed)
        image_feats.append(image_feat)
    image_embeds = torch.cat(image_embeds, dim=0)
    image_feats = torch.cat(image_feats, dim=0)
    return image_embeds, image_feats


@torch.no_grad()
def image_to_text(
    model,
    image_embeds,
    text_embeds,
    text_atts,
    sims_matrix,
    num_images,
    num_text,
    device,
    args,
):
    start_time = time.time()
    world_size = get_world_size()
    rank = get_rank()
    step = sims_matrix.size(0) // world_size + 1
    start = rank * step
    end = min(sims_matrix.size(0), start + step)
    k = args["k_test"]

    image_to_text_scores = torch.full((num_images, num_text), -100.0).to(device)
    for i, sims in enumerate(sims_matrix[start:end]):
        _, topk_idx = sims.topk(k, dim=0)

        score = model(
            image=image_embeds[start + i].repeat(k, 1, 1),
            text=text_embeds[topk_idx],
            text_atts=text_atts[topk_idx],
            input_type="multimodal",
            is_train=False,
        )
        image_to_text_scores[start + i, topk_idx] = score

        if i % args["log_every_n_steps"] == 0:
            total_time = time.time() - start_time
            time_str = "time {},".format(datetime.timedelta(seconds=int(total_time)))
            batch_str = "batch {}/{},".format(i, len(sims_matrix[start:end]))
            print("image to text retrieval", time_str, batch_str)
    return image_to_text_scores


@torch.no_grad()
def text_to_image(
    model,
    image_embeds,
    text_embeds,
    text_atts,
    sims_matrix,
    num_images,
    num_text,
    device,
    args,
):
    start_time = time.time()
    world_size = get_world_size()
    rank = get_rank()
    step = sims_matrix.size(0) // world_size + 1
    start = rank * step
    end = min(sims_matrix.size(0), start + step)
    k = args["k_test"]

    text_to_image_scores = torch.full((num_text, num_images), -100.0).to(device)
    for i, sims in enumerate(sims_matrix[start:end]):
        _, topk_idx = sims.topk(k, dim=0)
        score = model(
            image=image_embeds[topk_idx],
            text=text_embeds[start + i].repeat(k, 1, 1),
            text_atts=text_atts[start + i].repeat(k, 1, 1),
            input_type="multimodal",
            is_train=False,
        )
        text_to_image_scores[start + i, topk_idx] = score

        if i % args["log_every_n_steps"] == 0:
            total_time = time.time() - start_time
            time_str = "time {},".format(datetime.timedelta(seconds=int(total_time)))
            batch_str = "batch {}/{},".format(i, len(sims_matrix[start:end]))
            print("text to image retrieval", time_str, batch_str)
    return text_to_image_scores


@torch.no_grad()
def evaluation(model, datamodule, args, device):
    model.eval()

    text_loader = datamodule.text_dataloader()
    image_loader = datamodule.image_dataloader()
    num_images = len(datamodule.image_dataset)
    num_text = len(datamodule.text_dataset)

    text_embeds, text_feats, text_atts = encode_text(model, text_loader, device)
    image_embeds, image_feats = encode_image(model, image_loader, device)

    sims_matrix = image_feats @ text_feats.t()
    image_to_text_scores = image_to_text(
        model,
        image_embeds,
        text_embeds,
        text_atts,
        sims_matrix,
        num_images,
        num_text,
        device,
        args,
    )

    sims_matrix = sims_matrix.t()
    text_to_image_scores = text_to_image(
        model,
        image_embeds,
        text_embeds,
        text_atts,
        sims_matrix,
        num_images,
        num_text,
        device,
        args,
    )

    if is_dist_avail_and_initialized():
        dist.barrier()
        torch.distributed.all_reduce(
            image_to_text_scores, op=torch.distributed.ReduceOp.SUM
        )
        torch.distributed.all_reduce(
            text_to_image_scores, op=torch.distributed.ReduceOp.SUM
        )

    return image_to_text_scores.cpu(), text_to_image_scores.cpu()


@torch.no_grad()
def itm_eval(
    image_to_text_scores,
    text_to_image_scores,
    image_to_text_mapping,
    text_to_image_mapping,
):
    # Images to Text
    ranks = torch.zeros(image_to_text_scores.size(0))
    for index, score in enumerate(image_to_text_scores):
        inds = torch.flip(torch.argsort(score), dims=[0])
        rank = 1e10
        # each image has multiple text mappings
        # check retrieved inds with each ground truth mappping i
        for i in image_to_text_mapping[index]:
            tmp = torch.where(inds == i)[0][0]
            if tmp < rank:
                rank = tmp
        ranks[index] = rank

    # Compute metrics
    tr1 = 100.0 * len(torch.where(ranks < 1)[0]) / len(ranks)
    tr5 = 100.0 * len(torch.where(ranks < 5)[0]) / len(ranks)
    tr10 = 100.0 * len(torch.where(ranks < 10)[0]) / len(ranks)

    # Text to Images
    ranks = torch.zeros(text_to_image_scores.size(0))
    for index, score in enumerate(text_to_image_scores):
        inds = torch.flip(torch.argsort(score), dims=[0])
        ranks[index] = torch.where(inds == text_to_image_mapping[index])[0][0]

    # Compute metrics
    ir1 = 100.0 * len(torch.where(ranks < 1)[0]) / len(ranks)
    ir5 = 100.0 * len(torch.where(ranks < 5)[0]) / len(ranks)
    ir10 = 100.0 * len(torch.where(ranks < 10)[0]) / len(ranks)

    tr_mean = (tr1 + tr5 + tr10) / 3
    ir_mean = (ir1 + ir5 + ir10) / 3
    r_mean = (tr_mean + ir_mean) / 2

    eval_result = {
        "txt_r1": tr1,
        "txt_r5": tr5,
        "txt_r10": tr10,
        "txt_r_mean": tr_mean,
        "img_r1": ir1,
        "img_r5": ir5,
        "img_r10": ir10,
        "img_r_mean": ir_mean,
        "r_mean": r_mean,
    }
    return eval_result


@torch.no_grad()
def format_output(
    image_to_text_scores,
    text_to_image_scores,
    image_dataset,
    text_dataset,
):
    image_to_text_output = {}
    for index, score in enumerate(image_to_text_scores):
        image = image_dataset.images[index]
        top10_ids = torch.flip(torch.argsort(score), dims=[0])[:10]
        top10_text = [text_dataset.text[i] for i in top10_ids]
        image_to_text_output[index] = {
            "image": image,
            "output": top10_text,
        }
    text_to_image_output = {}
    for index, score in enumerate(text_to_image_scores):
        text = text_dataset.text[index]
        top10_ids = torch.flip(torch.argsort(score), dims=[0])[:10]
        top10_images = [image_dataset.images[i] for i in top10_ids]
        text_to_image_output[index] = {
            "text": text,
            "output": top10_images,
        }
    return image_to_text_output, text_to_image_output

@hydra.main(version_base=None, config_path="./conf", config_name="config")
def main_hydra(cfg: DictConfig):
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
        seed=cfg.workload.seed)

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
    
def run_training_job(config: FullConfig, train_logger: CSVLogger, val_logger: CSVLogger):
    if config.simulation_mode:
        config.accelerator = "cpu"
    fabric = Fabric(accelerator=config.accelerator, devices=config.devices,precision=config.job.precision)
    if config.job.seed is not None:
        seed_everything(config.job.seed)
    
    model = albef_model_for_retrieval(config, pretrained=True)

    optimizer_params = add_weight_decay(model, config.job.weight_decay)
    optimizer = AdamW(optimizer_params, lr=config.job.learning_rate)
    scheduler = CosineAnnealingWarmRestarts(
        optimizer, T_0=config.job.max_epochs, eta_min=config.job.min_lr
    )
    model, optimizer = fabric.setup(model, optimizer)

      # Dataloader selection
    bf_client: Optional[BatchFlowClient] = None
    try:
        if config.dataloader.name == "batchflow":
            bf_client = BatchFlowClient(
                dispatcher_host=config.dataloader.dispatcher_host,
                dispatcher_port=config.dataloader.dispatcher_port,
            )
        #     train_dataloader = setup_batchflow_dataloader(config, bf_client, logger)
        # elif config.dataloader.name == "coordl":
        #     train_dataloader = setup_coordl_dataloader(config, fabric)
        # elif config.dataloader.name == "torch":
        #     train_dataloader = setup_torch_dataloader(config, fabric)
        else:
            raise ValueError(f"Invalid dataloader name: {config.dataloader.name}")





    datamodule = RetrievalDataModule(**config["datamodule_args"])
    step_size = config["step_size"]
    warmup_steps = config["warmup_steps"]
    warmup_iterations = warmup_steps * step_size
    data_loader = datamodule.train_dataloader(is_distributed=False,num_tasks=get_world_size(),global_rank=get_rank())
    train_dataloader = fabric.setup_dataloaders(data_loader, move_to_device=config.accelerator != "cpu")
    
    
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



def main_old():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./examples/albef/configs/retrieval.yaml")
    args = parser.parse_args()
    config = yaml.load(open(args.config, "r"), Loader=yaml.Loader)

    init_distributed_mode(config)
    device = torch.device(config["device"])

    seed = config["seed"] + get_rank()
    torch.manual_seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    datamodule = RetrievalDataModule(**config["datamodule_args"])
    model = albef_model_for_retrieval(config, pretrained=True)
    model = model.to(device)
    if is_dist_avail_and_initialized():
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[config["gpu"]]
        )

    train(model, datamodule, config["training_args"], device)
    image_to_text_scores, text_to_image_scores = evaluation(
        model, datamodule, config["eval_args"], device
    )
    val_result = itm_eval(
        image_to_text_scores,
        text_to_image_scores,
        datamodule.image_dataset.image_to_text,
        datamodule.text_dataset.text_to_image,
    )
    image_to_text_output, text_to_image_output = format_output(
        image_to_text_scores,
        text_to_image_scores,
        datamodule.image_dataset,
        datamodule.text_dataset,
    )
    result = {
        "image_to_text_output": image_to_text_output,
        "text_to_image_output": text_to_image_output,
        **val_result,
    }
    torch.save(result, config["output_path"])


if __name__ == "__main__":
    main()