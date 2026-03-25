from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.common.io import ExperimentCsvWriters
from experiments.common.job_types import JobSpec
from experiments.common.metrics import build_aggregate_summary
from experiments.common.model_zoo import build_model
from experiments.common.multi_job_runner import (
    MultiJobRunResult,
    build_multi_job_batchflow_runtime,
    run_jobs_concurrently,
)
from experiments.common.runner_core import run_training_loop, set_seed
from experiments.multi_job.multi_job_configs import (
    MultiJobExperimentBundle,
    MultiJobExperimentConfig,
    experiment_registry,
)

LOGGER = logging.getLogger("batchflow.experiments.compare_multi_job")


def _run_pytorch_job(
    *,
    config: MultiJobExperimentConfig,
    job_spec: JobSpec,
    num_classes: int,
) -> MultiJobRunResult:
    from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset

    set_seed(config.seed)

    dataset = S3ImageFolderDataset(
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        prefix_uri=config.dataset_uri,
        split=config.split,
        region_name=config.region_name,
        transform_name=config.transform_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
        simulated_processing_delay_ms=config.simulated_processing_delay_ms,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        persistent_workers=False,
    )

    model_name = job_spec.model_name if job_spec.compute_mode == "real_model" else "tiny"
    model = build_model(
        model_name,
        num_classes=num_classes,
        pretrained=job_spec.pretrained,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    simulated_compute_time_ms = (
        job_spec.simulated_compute_time_ms
        if job_spec.compute_mode == "simulated"
        else 0.0
    )

    extra = {
        "system": job_spec.system,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "batchflow_worker_count": 0,
        "transform_name": config.transform_name,
        "scheduler_mode": "n/a",
    }

    step_rows, summary = run_training_loop(
        mode=job_spec.job_name,
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=config.num_steps,
        warmup_steps=config.warmup_steps,
        simulated_compute_time_ms=simulated_compute_time_ms,
        extra_summary=extra,
    )
    return MultiJobRunResult(step_rows=step_rows, summary_row=summary)


def _run_batchflow_job(
    *,
    config: MultiJobExperimentConfig,
    job_spec: JobSpec,
    num_classes: int,
) -> MultiJobRunResult:
    from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig

    dataset = BatchFlowIterableDataset(
        BatchFlowTorchConfig(
            planner_addr=config.planner_addr,
            job_id="",
            dataset_id=config.dataset_name,
            dataset_version=config.dataset_version,
            pipeline_id=f"imagefolder-{config.transform_name}-{job_spec.system}",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=config.batch_size,
            drop_last=False,
            shuffle=True,
            seed=config.seed,
            lookahead_batches=config.batchflow_lookahead_batches,
            request_poll_interval_seconds=0.05,
            fetch_timeout_seconds=30.0,
            planner_timeout_seconds=5.0,
            prefetch_batches=config.batchflow_prefetch_batches,
            queue_get_timeout_seconds=0.5,
        )
    )

    model_name = job_spec.model_name if job_spec.compute_mode == "real_model" else "tiny"
    model = build_model(
        model_name,
        num_classes=num_classes,
        pretrained=job_spec.pretrained,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    simulated_compute_time_ms = (
        job_spec.simulated_compute_time_ms
        if job_spec.compute_mode == "simulated"
        else 0.0
    )

    extra = {
        "system": job_spec.system,
        "job_name": job_spec.job_name,
        "compute_mode": job_spec.compute_mode,
        "model_name": job_spec.model_name,
        "batchflow_worker_count": config.total_batchflow_workers,
        "transform_name": config.transform_name,
        "scheduler_mode": config.scheduler_mode,
    }

    step_rows, summary = run_training_loop(
        mode=job_spec.job_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=config.num_steps,
        warmup_steps=config.warmup_steps,
        simulated_compute_time_ms=simulated_compute_time_ms,
        extra_summary=extra,
    )
    return MultiJobRunResult(step_rows=step_rows, summary_row=summary)


def _run_bundle(
    *,
    bundle: MultiJobExperimentBundle,
    writers: ExperimentCsvWriters,
    run_id: str,
    run_timestamp: str,
) -> None:
    from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest

    config = bundle.config

    LOGGER.info("starting multi-job experiment=%s", bundle.name)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=config.dataset_name,
        dataset_version=config.dataset_version,
        prefix_uri=config.dataset_uri,
        split=config.split,
        region_name=config.region_name,
    )
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    all_groups: list[
        tuple[str, tuple[JobSpec, ...], dict[str, MultiJobRunResult], MultiJobExperimentConfig]
    ] = []

    if "pytorch" in config.selected_systems and bundle.pytorch_jobs:
        pytorch_results = run_jobs_concurrently(
            job_specs=list(bundle.pytorch_jobs),
            target_fn=_run_pytorch_job,
            target_kwargs_builder=lambda job_spec: {
                "config": config,
                "job_spec": job_spec,
                "num_classes": num_classes,
            },
        )
        all_groups.append(("pytorch", bundle.pytorch_jobs, pytorch_results, config))

    if "batchflow_static" in config.selected_systems and bundle.batchflow_static_jobs:
        config_static = replace(config, scheduler_mode="static")
        runtime_static, num_classes_static = build_multi_job_batchflow_runtime(config_static)
        try:
            static_results = run_jobs_concurrently(
                job_specs=list(bundle.batchflow_static_jobs),
                target_fn=_run_batchflow_job,
                target_kwargs_builder=lambda job_spec: {
                    "config": config_static,
                    "job_spec": job_spec,
                    "num_classes": num_classes_static,
                },
            )
        finally:
            runtime_static.shutdown()

        all_groups.append(
            ("batchflow_static", bundle.batchflow_static_jobs, static_results, config_static)
        )

    if "batchflow_dynamic" in config.selected_systems and bundle.batchflow_dynamic_jobs:
        config_dynamic = replace(config, scheduler_mode="dynamic")
        runtime_dynamic, num_classes_dynamic = build_multi_job_batchflow_runtime(config_dynamic)
        try:
            dynamic_results = run_jobs_concurrently(
                job_specs=list(bundle.batchflow_dynamic_jobs),
                target_fn=_run_batchflow_job,
                target_kwargs_builder=lambda job_spec: {
                    "config": config_dynamic,
                    "job_spec": job_spec,
                    "num_classes": num_classes_dynamic,
                },
            )
        finally:
            runtime_dynamic.shutdown()

        all_groups.append(
            ("batchflow_dynamic", bundle.batchflow_dynamic_jobs, dynamic_results, config_dynamic)
        )

    for system_name, job_specs, result_map, this_config in all_groups:
        for job_spec in job_specs:
            result = result_map[job_spec.job_name]

            for row in result.step_rows:
                row["run_id"] = run_id
                row["run_timestamp"] = run_timestamp
                row["experiment_name"] = bundle.name
                row["experiment_config_name"] = bundle.name
                row["selected_systems"] = ",".join(this_config.selected_systems)
                row["system_group"] = system_name

            summary = dict(result.summary_row)
            summary["run_id"] = run_id
            summary["run_timestamp"] = run_timestamp
            summary["experiment_name"] = bundle.name
            summary["experiment_config_name"] = bundle.name
            summary["selected_systems"] = ",".join(this_config.selected_systems)
            summary["system_group"] = system_name

            writers.log_step_rows(result.step_rows)
            writers.log_summary_row(summary)

        aggregate = build_aggregate_summary(
            system_name=system_name,
            job_specs=list(job_specs),
            results=result_map,
            config=this_config,
        )
        aggregate["run_id"] = run_id
        aggregate["run_timestamp"] = run_timestamp
        aggregate["experiment_name"] = bundle.name
        aggregate["experiment_config_name"] = bundle.name
        aggregate["selected_systems"] = ",".join(this_config.selected_systems)

        writers.log_aggregate_summary_row(aggregate)
        writers.flush()

        LOGGER.info(
            "flushed results for experiment=%s system=%s",
            bundle.name,
            system_name,
        )
    writers.flush()
    LOGGER.info("finished experiment=%s", bundle.name)

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    selected_experiments = [
        "two_job_fast_slow_simulated",
        # "two_job_real_models",
    ]

    out_dir = Path("results") / "compare_multi_job"
    writers = ExperimentCsvWriters(
        out_dir,
        append_existing_all_summary_rows=True,
        append_existing_all_aggregate_summary_rows=True,
    )

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    for experiment_name in selected_experiments:
        bundle = registry[experiment_name]
        _run_bundle(
            bundle=bundle,
            writers=writers,
            run_id=run_id,
            run_timestamp=run_timestamp,
        )

    writers.close()
    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()