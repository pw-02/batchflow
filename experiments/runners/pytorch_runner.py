from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from experiments.common.model_zoo import build_model
from experiments.common.runner_core import (
    resolve_device_and_amp,
    run_training_loop,
    set_seed,
)
from experiments.config.types import (
    ExecutionConfig,
    PytorchSystemConfig,
    WorkloadConfig,
)


def build_pytorch_dataset(
    *,
    workload: WorkloadConfig,
) -> S3ImageFolderDataset:
    return S3ImageFolderDataset(
        dataset_id=workload.dataset_name,
        dataset_version=workload.dataset_version,
        prefix_uri=workload.dataset_uri,
        split=workload.split,
        region_name=workload.region_name,
        transform_name=workload.transform_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
        simulated_processing_delay_ms=workload.simulated_processing_delay_ms,
    )


def build_pytorch_dataloader(
    *,
    dataset: S3ImageFolderDataset,
    workload: WorkloadConfig,
    system: PytorchSystemConfig,
    execution: ExecutionConfig,
) -> DataLoader:
    device, _ = resolve_device_and_amp(
        execution.device,
        execution.use_amp,
    )

    persistent_workers = (
        system.persistent_workers
        if system.persistent_workers is not None
        else system.num_workers > 0
    )

    return DataLoader(
        dataset,
        batch_size=workload.batch_size,
        shuffle=workload.shuffle,
        drop_last=workload.drop_last,
        num_workers=system.num_workers,
        persistent_workers=persistent_workers if system.num_workers > 0 else False,
        pin_memory=(device.type == "cuda"),
    )


def run_pytorch_experiment(
    *,
    workload: WorkloadConfig,
    execution: ExecutionConfig,
    system: PytorchSystemConfig,
    run_name: str,
    pretrained: bool = False,
) -> dict[str, Any]:
    set_seed(workload.seed)

    device, use_amp = resolve_device_and_amp(
        execution.device,
        execution.use_amp,
    )

    execution.results_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_pytorch_dataset(
        workload=workload,
    )
    num_classes = len(dataset.class_to_idx)

    loader = build_pytorch_dataloader(
        dataset=dataset,
        workload=workload,
        system=system,
        execution=execution,
    )

    model = build_model(
        workload.model_name,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=workload.learning_rate,
    )
    criterion = nn.CrossEntropyLoss()

    step_rows, summary_row = run_training_loop(
        mode=run_name,
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=workload.num_steps,
        warmup_steps=workload.warmup_steps,
        extra_summary={
            "system": "pytorch",
            "run_name": run_name,
            "model_name": workload.model_name,
            "transform_name": workload.transform_name,
            "pytorch_num_workers": system.num_workers,
            "batchflow_worker_count": 0,
        },
        device=device,
        use_amp=use_amp,
        show_progress=True,
        progress_desc=run_name,
    )

    metrics = {
        "step_rows": step_rows,
        "summary_row": summary_row,
    }

    return {
        "runner": "pytorch",
        "workload": workload.__dict__,
        "system": system.to_dict,
        "execution": execution.to_dict,
        "metrics": metrics,
    }