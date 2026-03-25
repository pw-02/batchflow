from __future__ import annotations

import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import S3ImageFolderDataset
from batchflow.common.utils import SmoothedMeter, ResourceMonitor
from batchflow.experiments.single_job.single_job_configs import ExperimentConfig
from batchflow.experiments.io import ExperimentCsvWriters
from batchflow.planner.batch_planner import RollingBatchPlanner
from batchflow.planner.grpc_service import serve_grpc
from batchflow.planner.manifest_builder import build_s3_imagefolder_manifest
from batchflow.planner.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.planner.service import PlannerService
from batchflow.planner.store import PlannerStore
from batchflow.trainer.pytorch_dataset import BatchFlowIterableDataset, BatchFlowTorchConfig
from batchflow.worker.grpc_runtime import make_default_worker

LOGGER = logging.getLogger("batchflow.experiments.compare")


@dataclass(frozen=True)
class RunSpec:
    system: str
    run_name: str
    pytorch_num_workers: int = 0
    pytorch_persistent_workers: bool = False
    batchflow_worker_count: int = 0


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


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def _avg(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return 0.0
    return float(sum(vals) / len(vals))


def _sum(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    vals = [float(r[key]) for r in rows if key in r and r[key] is not None]
    if not vals:
        return 0.0
    return float(sum(vals))


def _throughput_from_rows(rows: list[dict]) -> tuple[float, float, float]:
    """
    Returns:
        total_time_sec, batches_per_sec, samples_per_sec

    These are computed from totals over the supplied rows, not by averaging
    per-step throughput values.
    """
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

def _run_training_loop(
    *,
    mode: str,
    batch_iter: Iterable[dict],
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    num_steps: int,
    warmup_steps: int,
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
                "avg_data_time_sec": data_time_meter.avg,
                "avg_compute_time_sec": compute_time_meter.avg,
                "avg_step_time_sec": step_time_meter.avg,
                "rolling_samples_per_sec": throughput_meter.avg,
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
            }
            if extra_summary:
                row.update(extra_summary)

            rows.append(row)

            LOGGER.info(
                "[%s] step=%s batch_size=%s loss=%.4f data=%.4fs compute=%.4fs step=%.4fs samples/sec=%.2f",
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

    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "total_time_sec": total_time_sec,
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


def run_pytorch_baseline(cfg: ExperimentConfig, spec: RunSpec) -> tuple[list[dict], dict]:
    LOGGER.info("running PyTorch baseline: %s", spec.run_name)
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
    num_classes = len(dataset.class_to_idx)

    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=spec.pytorch_num_workers,
        persistent_workers=(
            spec.pytorch_persistent_workers if spec.pytorch_num_workers > 0 else False
        ),
    )

    model = TinyImageModel(num_classes=num_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.CrossEntropyLoss()

    extra = {
        "system": spec.system,
        "run_name": spec.run_name,
        "pytorch_num_workers": spec.pytorch_num_workers,
        "pytorch_persistent_workers": int(spec.pytorch_persistent_workers),
        "batchflow_worker_count": 0,
        "transform_name": cfg.transform_name,
        "simulated_processing_delay_ms": cfg.simulated_processing_delay_ms,
        "planner_materializations": 0,
        "planner_reusable_hits": 0,
        "planner_transient_hits": 0,
        "planner_pending_responses": 0,
    }

    return _run_training_loop(
        mode=spec.run_name,
        batch_iter=loader,
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        num_steps=cfg.num_steps,
        warmup_steps=cfg.warmup_steps,
        extra_summary=extra,
    )


def run_batchflow(cfg: ExperimentConfig, spec: RunSpec) -> tuple[list[dict], dict]:
    LOGGER.info("running BatchFlow: %s", spec.run_name)
    _set_seed(cfg.seed)

    planner_addr = cfg.planner_addr
    local_run_id = f"{spec.run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    cache_root = cfg.tmp_dir / f"batchflow_compare_cache_{local_run_id}"

    if cache_root.exists():
        shutil.rmtree(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)

    store = PlannerStore()
    batch_planner = RollingBatchPlanner(lookahead_default=cfg.batchflow_lookahead_batches)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=4,
        )
    )
    planner_service = PlannerService(
        store=store,
        batch_planner=batch_planner,
        scheduler=scheduler,
    )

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
    planner_service.register_dataset(manifest)
    num_classes = int(manifest.metadata.get("num_classes", 1000))

    server = serve_grpc(planner_service, host="127.0.0.1", port=50051, max_workers=8)

    workers = []
    try:
        for i in range(spec.batchflow_worker_count):
            workers.append(
                make_default_worker(
                    planner_addr=planner_addr,
                    cache_root=str(cache_root),
                    worker_id=f"{spec.run_name}-worker-{i}",
                    fetch_host="127.0.0.1",
                    fetch_port=60061 + i,
                    transform_name=cfg.transform_name,
                    simulated_processing_delay_ms=cfg.simulated_processing_delay_ms,
                    enable_simulated_delay=False,
                    s3_threads=2,
                    decode_transform_threads=2,
                    poll_interval_seconds=0.05,
                    transient_storage_backend="memory", # memnory or disk

                )
            )

        for worker in workers:
            worker.start()

        time.sleep(0.5)

        dataset = BatchFlowIterableDataset(
            BatchFlowTorchConfig(
                planner_addr=planner_addr,
                job_id="",
                dataset_id=cfg.dataset_name,
                dataset_version=cfg.dataset_version,
                pipeline_id=f"imagefolder-{cfg.transform_name}",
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
        )

        model = TinyImageModel(num_classes=num_classes)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        criterion = nn.CrossEntropyLoss()

        extra = {
            "system": spec.system,
            "run_name": spec.run_name,
            "pytorch_num_workers": 0,
            "pytorch_persistent_workers": 0,
            "batchflow_worker_count": spec.batchflow_worker_count,
            "transform_name": cfg.transform_name,
            "simulated_processing_delay_ms": cfg.simulated_processing_delay_ms,
            "planner_materializations": 0,
            "planner_reusable_hits": 0,
            "planner_transient_hits": 0,
            "planner_pending_responses": 0,
        }

        rows, summary = _run_training_loop(
            mode=spec.run_name,
            batch_iter=dataset,
            model=model,
            optimizer=optimizer,
            criterion=criterion,
            num_steps=cfg.num_steps,
            warmup_steps=cfg.warmup_steps,
            extra_summary=extra,
        )

        planner_materializations = 0
        planner_reusable_hits = 0
        planner_transient_hits = 0
        planner_pending_responses = 0

        for job in store.list_jobs():
            metrics = store.get_job_metrics(job.job_id)
            planner_materializations += metrics.materializations
            planner_reusable_hits += metrics.reusable_hits
            planner_transient_hits += metrics.transient_hits
            planner_pending_responses += metrics.pending_responses

        summary["planner_materializations"] = planner_materializations
        summary["planner_reusable_hits"] = planner_reusable_hits
        summary["planner_transient_hits"] = planner_transient_hits
        summary["planner_pending_responses"] = planner_pending_responses
        return rows, summary

    finally:
        for worker in workers:
            try:
                worker.stop()
            except Exception:
                LOGGER.exception("failed to stop worker")
        try:
            planner_service.shutdown()
        except Exception:
            LOGGER.exception("failed to shutdown planner service")
        server.stop(0)
        if cache_root.exists():
            shutil.rmtree(cache_root, ignore_errors=True)


def build_run_specs(cfg: ExperimentConfig) -> list[RunSpec]:
    specs: list[RunSpec] = []

    for nw in cfg.pytorch_num_workers_options:
        specs.append(
            RunSpec(
                system="pytorch",
                run_name=f"pytorch_nw{nw}",
                pytorch_num_workers=nw,
                pytorch_persistent_workers=(cfg.pytorch_use_persistent_workers and nw > 0),
            )
        )

    for wc in cfg.batchflow_worker_count_options:
        specs.append(
            RunSpec(
                system="batchflow",
                run_name=f"batchflow_w{wc}",
                batchflow_worker_count=wc,
            )
        )

    return specs


def run_spec(cfg: ExperimentConfig, spec: RunSpec) -> tuple[list[dict], dict]:
    if spec.system == "pytorch":
        return run_pytorch_baseline(cfg, spec)
    if spec.system == "batchflow":
        return run_batchflow(cfg, spec)
    raise ValueError(f"unknown system: {spec.system}")


def _config_name(name: str, cfg: ExperimentConfig) -> str:
    return (
        f"{name}"
        f"_tfm-{cfg.transform_name}"
        f"_bs{cfg.batch_size}"
        f"_steps{cfg.num_steps}"
        f"_delay{int(cfg.simulated_processing_delay_ms)}ms"
        f"_seed{cfg.seed}"
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    from batchflow.experiments.single_job.single_job_configs import experiment_registry

    registry = experiment_registry()
    configs_to_run: list[tuple[str, ExperimentConfig]] = list(registry.items())

    out_dir = Path(configs_to_run[0][1].results_dir) / "compare_batchflow_vs_pytorch"
    writers = ExperimentCsvWriters(out_dir)

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    LOGGER.info("starting run_id=%s timestamp=%s", run_id, run_timestamp)

    for config_name, cfg in configs_to_run:
        cfg_name = _config_name(config_name, cfg)

        LOGGER.info(
            "starting experiment config=%s systems=%s settings=%s",
            cfg_name,
            cfg.selected_systems,
            asdict(cfg),
        )

        specs = [
            spec for spec in build_run_specs(cfg)
            if spec.system in cfg.selected_systems
        ]

        if not specs:
            LOGGER.warning(
                "no run specs selected for config=%s selected_systems=%s",
                cfg_name,
                cfg.selected_systems,
            )
            continue

        for spec in specs:
            LOGGER.info(
                "starting run: config=%s run=%s system=%s",
                cfg_name,
                spec.run_name,
                spec.system,
            )

            step_rows, summary = run_spec(cfg, spec)

            for row in step_rows:
                row["run_id"] = run_id
                row["run_timestamp"] = run_timestamp
                row["experiment_name"] = config_name
                row["experiment_config_name"] = cfg_name
                row["selected_systems"] = ",".join(cfg.selected_systems)

            summary["run_id"] = run_id
            summary["run_timestamp"] = run_timestamp
            summary["experiment_name"] = config_name
            summary["experiment_config_name"] = cfg_name
            summary["selected_systems"] = ",".join(cfg.selected_systems)

            writers.log_step_rows(step_rows)
            writers.log_summary_row(summary)

            LOGGER.info(
                "finished run: config=%s run=%s run_id=%s",
                cfg_name,
                spec.run_name,
                run_id,
            )

    writers.close()
    LOGGER.info("all experiments complete. results in %s", out_dir.resolve())


if __name__ == "__main__":
    main()