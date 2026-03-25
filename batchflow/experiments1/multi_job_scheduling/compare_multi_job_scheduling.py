from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from batchflow.common.utils import ResourceMonitor, SmoothedMeter
from batchflow.experiments.io import ExperimentCsvWriters
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker
from batchflow.experiments.multi_job_scheduling.multi_job_configs import * 

LOGGER = logging.getLogger("batchflow.experiments.multi_job")


@dataclass(frozen=True)
class JobSpec:
    job_name: str
    simulated_compute_time_s: float
    system: str  # "pytorch" | "batchflow_static" | "batchflow_dynamic"


@dataclass(frozen=True)
class JobRunResult:
    step_rows: list[dict]
    summary_row: dict

# ---------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------


class TinyImageModel(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def _avg(rows: list[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def _sum(rows: list[dict], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return 0.0
    return float(sum(vals))


def _throughput_from_rows(rows: list[dict]) -> tuple[float, float, float]:
    if not rows:
        return 0.0, 0.0, 0.0

    total_time_sec = _sum(rows, "step_time_sec")
    if total_time_sec <= 0.0:
        return 0.0, 0.0, 0.0

    total_batches = len(rows)
    total_samples = sum(int(r.get("batch_size", 0)) for r in rows)

    batches_per_sec = total_batches / total_time_sec
    samples_per_sec = total_samples / total_time_sec
    return float(total_time_sec), float(batches_per_sec), float(samples_per_sec)


def prepare_model_images(images: torch.Tensor) -> torch.Tensor:
    if images.dtype == torch.uint8:
        return images.float().div_(255.0)
    return images.float()


# ---------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------


def _run_training_loop(
    *,
    mode: str,
    batch_iter: Iterable[dict],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    num_steps: int,
    warmup_steps: int,
    simulated_compute_time_s: float,
    extra_summary: dict | None = None,
) -> tuple[list[dict], dict]:
    data_time_meter = SmoothedMeter(window_size=20)
    compute_time_meter = SmoothedMeter(window_size=20)
    step_time_meter = SmoothedMeter(window_size=20)
    throughput_meter = SmoothedMeter(window_size=20)

    resource_monitor = ResourceMonitor(sample_interval_seconds=0.25, logger=LOGGER)
    resource_monitor.start()

    rows: list[dict] = []
    model.train()
    step = 0
    batch_iter_obj = iter(batch_iter)
    start_time = time.perf_counter()

    try:
        while step < num_steps:
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            try:
                batch = next(batch_iter_obj)
            except StopIteration:
                break
            data_time_sec = time.perf_counter() - data_start

            baseline_io_time_sec = 0.0
            baseline_decode_time_sec = 0.0
            baseline_transform_time_sec = 0.0

            batchflow_worker_io_time_sec = 0.0
            batchflow_worker_decode_time_sec = 0.0
            batchflow_worker_transform_time_sec = 0.0
            batchflow_worker_stack_time_sec = 0.0
            batchflow_worker_serialize_time_sec = 0.0
            batchflow_fetch_time_sec = 0.0

            batchflow_planner_rpc_time_sec = 0.0
            batchflow_planner_sleep_time_sec = 0.0
            batchflow_planner_wait_total_time_sec = 0.0
            batchflow_planner_pending_polls = 0.0

            if "io_time_sec" in batch:
                baseline_io_time_sec = float(batch["io_time_sec"].sum().item())
            if "decode_time_sec" in batch:
                baseline_decode_time_sec = float(batch["decode_time_sec"].sum().item())
            if "transform_time_sec" in batch:
                baseline_transform_time_sec = float(batch["transform_time_sec"].sum().item())

            if "worker_io_time_sec" in batch:
                batchflow_worker_io_time_sec = float(batch["worker_io_time_sec"].sum().item())
            if "worker_decode_time_sec" in batch:
                batchflow_worker_decode_time_sec = float(batch["worker_decode_time_sec"].sum().item())
            if "worker_transform_time_sec" in batch:
                batchflow_worker_transform_time_sec = float(batch["worker_transform_time_sec"].sum().item())
            if "worker_stack_time_sec" in batch:
                batchflow_worker_stack_time_sec = float(batch["worker_stack_time_sec"])
            if "worker_serialize_time_sec" in batch:
                batchflow_worker_serialize_time_sec = float(batch["worker_serialize_time_sec"])
            if "fetch_time_sec" in batch:
                batchflow_fetch_time_sec = float(batch["fetch_time_sec"])

            if "planner_rpc_time_sec" in batch:
                batchflow_planner_rpc_time_sec = float(batch["planner_rpc_time_sec"])
            if "planner_sleep_time_sec" in batch:
                batchflow_planner_sleep_time_sec = float(batch["planner_sleep_time_sec"])
            if "planner_wait_total_time_sec" in batch:
                batchflow_planner_wait_total_time_sec = float(batch["planner_wait_total_time_sec"])
            if "planner_pending_polls" in batch:
                batchflow_planner_pending_polls = float(batch["planner_pending_polls"])

            images = prepare_model_images(batch["image"])
            labels = batch["label"].long()

            compute_start = time.perf_counter()
            if simulated_compute_time_s > 0:
                time.sleep(simulated_compute_time_s)
                loss = torch.tensor(0.0)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            compute_time_sec = time.perf_counter() - compute_start
            step_time_sec = time.perf_counter() - step_start

            batch_size = int(images.shape[0])
            samples_per_sec = batch_size / max(step_time_sec, 1e-12)
            is_warmup = step < warmup_steps

            data_time_meter.update(data_time_sec)
            compute_time_meter.update(compute_time_sec)
            step_time_meter.update(step_time_sec)
            throughput_meter.update(samples_per_sec)

            row = {
                "mode": mode,
                "step": step,
                "warmup": int(is_warmup),
                "batch_size": batch_size,
                "loss": float(loss.item()),
                "data_time_sec": data_time_sec,
                "compute_time_sec": compute_time_sec,
                "step_time_sec": step_time_sec,
                "samples_per_sec": samples_per_sec,
                "rolling_samples_per_sec": throughput_meter.avg,
                "avg_data_time_sec": data_time_meter.avg,
                "avg_compute_time_sec": compute_time_meter.avg,
                "avg_step_time_sec": step_time_meter.avg,
                "batch_index": int(batch.get("batch_index", -1)),
                "batch_id": str(batch.get("batch_id", "")),
                "job_id": str(batch.get("job_id", "")),
                "baseline_io_time_sec": baseline_io_time_sec,
                "baseline_decode_time_sec": baseline_decode_time_sec,
                "baseline_transform_time_sec": baseline_transform_time_sec,
                "batchflow_worker_io_time_sec": batchflow_worker_io_time_sec,
                "batchflow_worker_decode_time_sec": batchflow_worker_decode_time_sec,
                "batchflow_worker_transform_time_sec": batchflow_worker_transform_time_sec,
                "batchflow_worker_stack_time_sec": batchflow_worker_stack_time_sec,
                "batchflow_worker_serialize_time_sec": batchflow_worker_serialize_time_sec,
                "batchflow_fetch_time_sec": batchflow_fetch_time_sec,
                "batchflow_planner_rpc_time_sec": batchflow_planner_rpc_time_sec,
                "batchflow_planner_sleep_time_sec": batchflow_planner_sleep_time_sec,
                "batchflow_planner_wait_total_time_sec": batchflow_planner_wait_total_time_sec,
                "batchflow_planner_pending_polls": batchflow_planner_pending_polls,
                "elapsed_time_sec": time.perf_counter() - start_time,
                "simulated_compute_time_s": simulated_compute_time_s,
            }
            if extra_summary:
                row.update(extra_summary)

            rows.append(row)

            LOGGER.info(
                "[%s] step=%s batch_size=%s loss=%.4f data=%.4fs compute=%.4fs step=%.4fs sps=%.2f",
                mode,
                step,
                batch_size,
                float(loss.item()),
                data_time_sec,
                compute_time_sec,
                step_time_sec,
                samples_per_sec,
            )

            step += 1

    finally:
        close_fn = getattr(batch_iter_obj, "close", None)
        if callable(close_fn):
            close_fn()

    resource_summary = resource_monitor.stop()

    valid_rows = rows[warmup_steps:] if len(rows) > warmup_steps else rows
    total_time_sec, batches_per_sec, samples_per_sec = _throughput_from_rows(valid_rows)
    avg_data_time_sec = _avg(valid_rows, "data_time_sec")
    avg_compute_time_sec = _avg(valid_rows, "compute_time_sec")
    data_bottleneck_percent = avg_data_time_sec / max(avg_data_time_sec + avg_compute_time_sec, 1e-12)
    data_to_compute_ratio = avg_data_time_sec / max(avg_compute_time_sec, 1e-12)
    data_bottleneck_percent = avg_data_time_sec / max(
        avg_data_time_sec + avg_compute_time_sec, 1e-12
    )
    
    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "total_time_sec": total_time_sec,
        "data_to_compute_ratio": data_to_compute_ratio,
        "data_bottleneck_percent": data_bottleneck_percent,
        "batches_per_sec": batches_per_sec,
        "samples_per_sec": samples_per_sec,
        "avg_data_time_sec": _avg(valid_rows, "data_time_sec"),
        "avg_compute_time_sec": _avg(valid_rows, "compute_time_sec"),
        "avg_step_time_sec": _avg(valid_rows, "step_time_sec"),
        "avg_baseline_io_time_sec": _avg(valid_rows, "baseline_io_time_sec"),
        "avg_baseline_decode_time_sec": _avg(valid_rows, "baseline_decode_time_sec"),
        "avg_baseline_transform_time_sec": _avg(valid_rows, "baseline_transform_time_sec"),
        "avg_batchflow_worker_io_time_sec": _avg(valid_rows, "batchflow_worker_io_time_sec"),
        "avg_batchflow_worker_decode_time_sec": _avg(valid_rows, "batchflow_worker_decode_time_sec"),
        "avg_batchflow_worker_transform_time_sec": _avg(valid_rows, "batchflow_worker_transform_time_sec"),
        "avg_batchflow_worker_stack_time_sec": _avg(valid_rows, "batchflow_worker_stack_time_sec"),
        "avg_batchflow_worker_serialize_time_sec": _avg(valid_rows, "batchflow_worker_serialize_time_sec"),
        "avg_batchflow_fetch_time_sec": _avg(valid_rows, "batchflow_fetch_time_sec"),
        "avg_batchflow_planner_rpc_time_sec": _avg(valid_rows, "batchflow_planner_rpc_time_sec"),
        "avg_batchflow_planner_sleep_time_sec": _avg(valid_rows, "batchflow_planner_sleep_time_sec"),
        "avg_batchflow_planner_wait_total_time_sec": _avg(valid_rows, "batchflow_planner_wait_total_time_sec"),
        "avg_batchflow_planner_pending_polls": _avg(valid_rows, "batchflow_planner_pending_polls"),
        **resource_summary,
    }
    if extra_summary:
        summary.update(extra_summary)

    return rows, summary


# ---------------------------------------------------------------------
# Single job runners
# ---------------------------------------------------------------------


def _run_pytorch_job(
    *,
    cfg: MultiJobExperimentConfig,
    job_spec: JobSpec,
    num_classes: int,
    num_dataload_workers: int = 0,
) -> JobRunResult:
    _set_seed(cfg.seed)

    dataset = S3ImageFolderDataset(
        dataset_id=cfg.dataset_name,
        dataset_version=cfg.dataset_version,
        prefix_uri=cfg.dataset_uri,
        split=cfg.split,
        region_name=cfg.region_name,
        transform_name=cfg.transform_name,
        use_cached_manifest=True,
        write_manifest_if_missing=True,
        simulated_processing_delay_ms=cfg.simulated_processing_delay_ms,
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=num_dataload_workers,
        persistent_workers=False,
    )

    model = TinyImageModel(num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()

    extra = {
        "system": job_spec.system,
        "job_name": job_spec.job_name,
        "batchflow_worker_count": 0,
        "transform_name": cfg.transform_name,
    }

    step_rows, summary = _run_training_loop(
        mode=job_spec.job_name,
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=cfg.num_steps,
        warmup_steps=cfg.warmup_steps,
        simulated_compute_time_s=job_spec.simulated_compute_time_s,
        extra_summary=extra,
    )
    return JobRunResult(step_rows=step_rows, summary_row=summary)


def _make_batchflow_dataset(
    *,
    cfg: MultiJobExperimentConfig,
    job_spec: JobSpec,
) -> BatchFlowIterableDataset:
    pipeline_id = f"imagefolder-{cfg.transform_name}"
    if job_spec.system == "batchflow_dynamic":
        pipeline_id = f"{pipeline_id}-dynamic"
    elif job_spec.system == "batchflow_static":
        pipeline_id = f"{pipeline_id}-static"

    ds_cfg = BatchFlowTorchConfig(
        planner_addr=cfg.planner_addr,
        job_id="",
        dataset_id=cfg.dataset_name,
        dataset_version=cfg.dataset_version,
        pipeline_id=pipeline_id,
        pipeline_version="v1",
        epoch=0,
        rank=0,
        world_size=1,
        batch_size=cfg.batch_size,
        drop_last=False,
        shuffle=True,
        seed=cfg.seed,
        lookahead_batches=cfg.batchflow_lookahead_batches,
        request_poll_interval_seconds=0.05,
        fetch_timeout_seconds=30.0,
        planner_timeout_seconds=5.0,
        prefetch_batches=cfg.batchflow_prefetch_batches,
        queue_get_timeout_seconds=0.5,
    )
    return BatchFlowIterableDataset(ds_cfg)


def _run_batchflow_job(
    *,
    cfg: MultiJobExperimentConfig,
    job_spec: JobSpec,
    num_classes: int,
) -> JobRunResult:
    model = TinyImageModel(num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()

    dataset = _make_batchflow_dataset(cfg=cfg, job_spec=job_spec)

    extra = {
        "system": job_spec.system,
        "job_name": job_spec.job_name,
        "batchflow_worker_count": cfg.total_batchflow_workers,
        "transform_name": cfg.transform_name,
        "scheduler_mode": cfg.scheduler_mode,
    }

    step_rows, summary = _run_training_loop(
        mode=job_spec.job_name,
        batch_iter=dataset,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=cfg.num_steps,
        warmup_steps=cfg.warmup_steps,
        simulated_compute_time_s=job_spec.simulated_compute_time_s,
        extra_summary=extra,
    )
    return JobRunResult(step_rows=step_rows, summary_row=summary)


# ---------------------------------------------------------------------
# Threaded runner
# ---------------------------------------------------------------------


class _JobThread(threading.Thread):
    def __init__(self, *, target, kwargs: dict, name: str) -> None:
        super().__init__(name=name, daemon=True)
        self._target = target
        self._kwargs = kwargs
        self.result: Optional[JobRunResult] = None
        self.error: Optional[BaseException] = None

    def run(self) -> None:
        try:
            self.result = self._target(**self._kwargs)
        except BaseException as exc:
            self.error = exc


def _run_jobs_concurrently(
    *,
    job_specs: list[JobSpec],
    target_fn,
    target_kwargs_builder,
) -> dict[str, JobRunResult]:
    threads: list[_JobThread] = []

    for job_spec in job_specs:
        th = _JobThread(
            target=target_fn,
            kwargs=target_kwargs_builder(job_spec),
            name=f"job-thread-{job_spec.job_name}",
        )
        threads.append(th)

    for th in threads:
        th.start()

    for th in threads:
        th.join()

    results: dict[str, JobRunResult] = {}
    for th in threads:
        if th.error is not None:
            raise th.error
        assert th.result is not None
        results[th.result.summary_row["job_name"]] = th.result

    return results


# ---------------------------------------------------------------------
# BatchFlow env
# ---------------------------------------------------------------------


@dataclass
class BatchFlowRuntime:
    planner_service: PlannerService
    planner_server: object
    workers: list
    store: PlannerStore
    cache_root: Path

    def shutdown(self) -> None:
        for worker in self.workers:
            try:
                worker.stop()
            except Exception:
                LOGGER.exception("failed to stop worker")

        try:
            self.planner_service.shutdown()
        except Exception:
            LOGGER.exception("failed to shutdown planner service")

        try:
            self.planner_server.stop(0)
        except Exception:
            LOGGER.exception("failed to stop planner server")

        if self.cache_root.exists():
            shutil.rmtree(self.cache_root, ignore_errors=True)


def _build_batchflow_runtime(cfg: MultiJobExperimentConfig) -> tuple[BatchFlowRuntime, int]:
    cache_root = cfg.tmp_dir / f"multi_job_cache_{time.strftime('%Y%m%d_%H%M%S')}"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    manifest = build_s3_imagefolder_manifest(
        dataset_id=cfg.dataset_name,
        dataset_version=cfg.dataset_version,
        prefix_uri=cfg.dataset_uri,
        split=cfg.split,
        region_name=cfg.region_name,
        extra_sample_metadata={
            "transform_name": cfg.transform_name,
            "simulated_processing_delay_ms": str(cfg.simulated_processing_delay_ms),
        },
    )
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(lookahead_default=cfg.batchflow_lookahead_batches)

    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=cfg.scheduler_ready_ahead_target,
        )
    )

    planner_service = PlannerService(
        store=store,
        batch_planner=batch_planner,
        scheduler=scheduler,
    )
    planner_service.register_dataset(manifest)

    planner_server = serve_grpc(
        planner_service,
        host="127.0.0.1",
        port=cfg.planner_port,
        max_workers=8,
    )

    workers = []
    for i in range(cfg.total_batchflow_workers):
        worker = make_default_worker(
            planner_addr=cfg.planner_addr,
            cache_root=str(cache_root),
            worker_id=f"multi-worker-{i}",
            fetch_host="127.0.0.1",
            fetch_port=cfg.batchflow_worker_fetch_ports_start + i,
            transform_name=cfg.transform_name,
            simulated_processing_delay_ms=cfg.simulated_processing_delay_ms,
            enable_simulated_delay=False,
            records_per_second=0.0,
            s3_threads=cfg.batchflow_s3_threads,
            decode_transform_threads=cfg.batchflow_decode_transform_threads,
            poll_interval_seconds=cfg.batchflow_worker_poll_interval_seconds,
            transient_storage_backend=cfg.transient_storage_backend,
        )
        workers.append(worker)

    for worker in workers:
        worker.start()

    time.sleep(0.5)

    runtime = BatchFlowRuntime(
        planner_service=planner_service,
        planner_server=planner_server,
        workers=workers,
        store=store,
        cache_root=cache_root,
    )
    return runtime, num_classes


# ---------------------------------------------------------------------
# Aggregate summaries
# ---------------------------------------------------------------------


def _build_aggregate_summary(
    *,
    system_name: str,
    job_specs: list[JobSpec],
    results: dict[str, JobRunResult],
    cfg: MultiJobExperimentConfig,
) -> dict:
    per_job_summaries = [results[js.job_name].summary_row for js in job_specs]

    total_samples_per_sec = sum(float(r["samples_per_sec"]) for r in per_job_summaries)
    mean_samples_per_sec = total_samples_per_sec / max(1, len(per_job_summaries))

    avg_data_time = sum(float(r["avg_data_time_sec"]) for r in per_job_summaries) / max(1, len(per_job_summaries))
    avg_compute_time = sum(float(r["avg_compute_time_sec"]) for r in per_job_summaries) / max(1, len(per_job_summaries))
    avg_step_time = sum(float(r["avg_step_time_sec"]) for r in per_job_summaries) / max(1, len(per_job_summaries))
    avg_planner_wait = sum(float(r.get("avg_batchflow_planner_wait_total_time_sec", 0.0)) for r in per_job_summaries) / max(1, len(per_job_summaries))

    fast_job = min(job_specs, key=lambda x: x.simulated_compute_time_s)
    slow_job = max(job_specs, key=lambda x: x.simulated_compute_time_s)

    fast_job_sps = float(results[fast_job.job_name].summary_row["samples_per_sec"])
    slow_job_sps = float(results[slow_job.job_name].summary_row["samples_per_sec"])
    data_to_compute_ratio = avg_data_time / max(avg_compute_time, 1e-12)
    data_bottleneck_percent = avg_data_time / max(
        avg_data_time + avg_compute_time, 1e-12
    )
    # total_batches_per_sec = sum(float(r["batches_per_sec"]) for r in per_job_summaries)
    # mean_batches_per_sec = total_batches_per_sec / max(1, len(per_job_summaries))

    out = {
        "mode": system_name,
        "num_jobs": len(job_specs),
        "data_to_compute_ratio": data_to_compute_ratio,
        "data_bottleneck_percent": data_bottleneck_percent,
        "total_samples_per_sec": total_samples_per_sec,
        "mean_job_samples_per_sec": mean_samples_per_sec,
        "mean_job_avg_data_time_sec": avg_data_time,
        "mean_job_avg_compute_time_sec": avg_compute_time,
        "mean_job_avg_step_time_sec": avg_step_time,
        "mean_job_avg_batchflow_planner_wait_total_time_sec": avg_planner_wait,
        "fast_job_name": fast_job.job_name,
        "fast_job_simulated_compute_time_s": fast_job.simulated_compute_time_s,
        "fast_job_samples_per_sec": fast_job_sps,
        "slow_job_name": slow_job.job_name,
        "slow_job_simulated_compute_time_s": slow_job.simulated_compute_time_s,
        "slow_job_samples_per_sec": slow_job_sps,
        "system": system_name,
        "batchflow_worker_count": cfg.total_batchflow_workers if "batchflow" in system_name else 0,
        "transform_name": cfg.transform_name,
        "scheduler_mode": cfg.scheduler_mode if "batchflow" in system_name else "n/a",
    }
    return out


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    registry = experiment_registry()

    selected_experiments = [
        "two_job_fast_slow",
        # "three_job_mixed",
    ]

    out_dir = Path("results") / "compare_multi_job_scheduling"
    writers = ExperimentCsvWriters(out_dir, append_existing_all_summary_rows=True)

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    for exp_name in selected_experiments:
        bundle = registry[exp_name]
        cfg = bundle.config

        LOGGER.info(
            "starting experiment=%s config=%s",
            exp_name,
            asdict(cfg),
        )

        manifest = build_s3_imagefolder_manifest(
            dataset_id=cfg.dataset_name,
            dataset_version=cfg.dataset_version,
            prefix_uri=cfg.dataset_uri,
            split=cfg.split,
            region_name=cfg.region_name,
        )
        num_classes = int(manifest.metadata.get("num_classes", 1000))

        all_groups: list[tuple[str, tuple[JobSpec, ...], dict[str, JobRunResult], MultiJobExperimentConfig]] = []

        if "pytorch" in cfg.selected_systems and bundle.pytorch_jobs:
            pytorch_results = _run_jobs_concurrently(
                job_specs=list(bundle.pytorch_jobs),
                target_fn=_run_pytorch_job,
                target_kwargs_builder=lambda job_spec: {
                    "cfg": cfg,
                    "job_spec": job_spec,
                    "num_classes": num_classes,
                },
            )
            all_groups.append(("pytorch", bundle.pytorch_jobs, pytorch_results, cfg))

        if "batchflow_static" in cfg.selected_systems and bundle.batchflow_static_jobs:
            cfg_static = replace(cfg, scheduler_mode="static")
            runtime_static, num_classes_static = _build_batchflow_runtime(cfg_static)
            try:
                static_results = _run_jobs_concurrently(
                    job_specs=list(bundle.batchflow_static_jobs),
                    target_fn=_run_batchflow_job,
                    target_kwargs_builder=lambda job_spec: {
                        "cfg": cfg_static,
                        "job_spec": job_spec,
                        "num_classes": num_classes_static,
                    },
                )
            finally:
                runtime_static.shutdown()

            all_groups.append(("batchflow_static", bundle.batchflow_static_jobs, static_results, cfg_static))

        if "batchflow_dynamic" in cfg.selected_systems and bundle.batchflow_dynamic_jobs:
            cfg_dynamic = replace(cfg, scheduler_mode="dynamic")
            runtime_dynamic, num_classes_dynamic = _build_batchflow_runtime(cfg_dynamic)
            try:
                dynamic_results = _run_jobs_concurrently(
                    job_specs=list(bundle.batchflow_dynamic_jobs),
                    target_fn=_run_batchflow_job,
                    target_kwargs_builder=lambda job_spec: {
                        "cfg": cfg_dynamic,
                        "job_spec": job_spec,
                        "num_classes": num_classes_dynamic,
                    },
                )
            finally:
                runtime_dynamic.shutdown()

            all_groups.append(("batchflow_dynamic", bundle.batchflow_dynamic_jobs, dynamic_results, cfg_dynamic))

        for system_name, job_specs, result_map, this_cfg in all_groups:
            for job_spec in job_specs:
                result = result_map[job_spec.job_name]

                for row in result.step_rows:
                    row["run_id"] = run_id
                    row["run_timestamp"] = run_timestamp
                    row["experiment_name"] = exp_name
                    row["experiment_config_name"] = exp_name
                    row["selected_systems"] = ",".join(this_cfg.selected_systems)
                    row["system_group"] = system_name

                summary = dict(result.summary_row)
                summary["run_id"] = run_id
                summary["run_timestamp"] = run_timestamp
                summary["experiment_name"] = exp_name
                summary["experiment_config_name"] = exp_name
                summary["selected_systems"] = ",".join(this_cfg.selected_systems)
                summary["system_group"] = system_name

                writers.log_step_rows(result.step_rows)
                writers.log_summary_row(summary)

            aggregate = _build_aggregate_summary(
                system_name=system_name,
                job_specs=list(job_specs),
                results=result_map,
                cfg=this_cfg,
            )
            aggregate["run_id"] = run_id
            aggregate["run_timestamp"] = run_timestamp
            aggregate["experiment_name"] = exp_name
            aggregate["experiment_config_name"] = exp_name
            aggregate["selected_systems"] = ",".join(this_cfg.selected_systems)

            writers.log_aggregate_summary_row(aggregate)

    writers.close()
    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()