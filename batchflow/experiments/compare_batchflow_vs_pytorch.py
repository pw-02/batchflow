from __future__ import annotations

import csv
import logging
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable

import torch
from torch import nn
from torch.utils.data import DataLoader

from batchflow.baselines.pytorch_s3_dataset import ResizeToTensor, S3ImageFolderDataset
from batchflow.common.utils import SmoothedMeter
from batchflow.experiments.configs import ExperimentConfig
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


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def _write_rows(path: Path, rows: list[dict]) -> None:
    _ensure_dir(path.parent)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _avg(rows: list[dict], key: str) -> float:
    if not rows:
        return 0.0
    return float(sum(float(r[key]) for r in rows) / len(rows))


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

    rows: list[dict] = []
    model.train()
    step = 0
    batch_iter_obj = iter(batch_iter)

    try:
        while step < num_steps:
            step_start = time.perf_counter()

            data_start = time.perf_counter()
            try:
                batch = next(batch_iter_obj)
            except StopIteration:
                break
            data_time_sec = time.perf_counter() - data_start

            images = batch["image"]
            labels = batch["label"]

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
                "avg_samples_per_sec": throughput_meter.avg,
                "batch_index": int(batch.get("batch_index", -1)),
                "batch_id": str(batch.get("batch_id", "")),
                "job_id": str(batch.get("job_id", "")),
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

    valid_rows = rows[warmup_steps:] if len(rows) > warmup_steps else rows
    summary = {
        "mode": mode,
        "steps_completed": len(rows),
        "avg_data_time_sec": _avg(valid_rows, "data_time_sec"),
        "avg_compute_time_sec": _avg(valid_rows, "compute_time_sec"),
        "avg_step_time_sec": _avg(valid_rows, "step_time_sec"),
        "avg_samples_per_sec": _avg(valid_rows, "samples_per_sec"),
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
    run_id = f"{spec.run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    cache_root = cfg.tmp_dir / f"batchflow_compare_cache_{run_id}"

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

    server = serve_grpc(planner_service, host="127.0.0.1", port=50051)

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
                pipeline_id="imagefolder-s3-pipeline",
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

def _config_name(cfg: ExperimentConfig) -> str:
    return (
        f"{cfg.dataset_name}"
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

    from batchflow.experiments.configs import all_experiments

    all_step_rows: list[dict] = []
    all_summary_rows: list[dict] = []

    for cfg in all_experiments():
        cfg_name = _config_name(cfg)
        LOGGER.info("starting experiment config: %s", asdict(cfg))

        for spec in build_run_specs(cfg):
            LOGGER.info("starting run: config=%s run=%s", cfg_name, spec.run_name)
            step_rows, summary = run_spec(cfg, spec)

            for row in step_rows:
                row["experiment_name"] = cfg_name
            summary["experiment_name"] = cfg_name

            all_step_rows.extend(step_rows)
            all_summary_rows.append(summary)

            LOGGER.info(
                "finished run: config=%s run=%s summary=%s",
                cfg_name,
                spec.run_name,
                summary,
            )

    # Write one combined output
    out_dir = Path("artifacts") / "compare_batchflow_vs_pytorch"
    _ensure_dir(out_dir)

    _write_rows(out_dir / "all_step_rows.csv", all_step_rows)
    _write_rows(out_dir / "all_summary_rows.csv", all_summary_rows)

    LOGGER.info("wrote results to %s", out_dir.resolve())

if __name__ == "__main__":
    main()