"""
Benchmark: coordinator Maintain Loop with S3 Image Dataset

This script benchmarks coordinator-side maintenance work using a real S3-backed
ImageFolder-style dataset manifest.

It measures:
- _refresh_planned_window_if_needed(job_id, force=True)
- _maintain_job(job_id)

Why this exists
---------------
The in-process get_next_batch() hot path can be very cheap on synthetic data,
but coordinator maintenance may behave differently on a real image dataset with a
larger manifest and richer sample metadata.

This benchmark helps answer:
    "How expensive is coordinator background work on my real dataset?"

Notes
-----
- This does NOT fetch image bytes from S3 during coordinator maintenance.
- It only uses the S3 dataset manifest and coordinator-side batch construction.
- It is intended to isolate coordinator cost from worker/materialization cost.
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any

from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_s3_imagefolder_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import OpenJobRequest, coordinatorService
from batchflow.coordinator.store import coordinatorStore


def _format_stats(name: str, values: list[float]) -> str:
    if not values:
        return f"{name}: n=0"
    return (
        f"{name}: "
        f"mean={statistics.mean(values):.6f}s "
        f"median={statistics.median(values):.6f}s "
        f"min={min(values):.6f}s "
        f"max={max(values):.6f}s"
    )


def _build_service(
    *,
    lookahead_default: int,
    lookahead_candidate_window: int,
    ready_ahead_target: int,
) -> tuple[coordinatorService, coordinatorStore]:
    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=lookahead_default)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=lookahead_candidate_window,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=ready_ahead_target,
        )
    )
    service = coordinatorService(
        store=store,
        batch_coordinator=batch_coordinator,
        scheduler=scheduler,
    )
    return service, store


def _open_job(
    *,
    service: coordinatorService,
    dataset_id: str,
    dataset_version: str,
    batch_size: int,
    lookahead_batches: int,
    shuffle: bool,
    seed: int,
) -> str:
    resp = service.open_job(
        OpenJobRequest(
            job_id="",
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            pipeline_id="coordinator-bench-s3-pipeline",
            pipeline_version="v1",
            epoch=0,
            rank=0,
            world_size=1,
            batch_size=batch_size,
            drop_last=False,
            shuffle=shuffle,
            seed=seed,
            lookahead_batches=lookahead_batches,
            metadata={},
        )
    )
    return resp.job_id


def main(args: Any) -> None:
    service, store = _build_service(
        lookahead_default=args.lookahead_default,
        lookahead_candidate_window=args.lookahead_candidate_window,
        ready_ahead_target=args.ready_ahead_target,
    )

    try:
        manifest = build_s3_imagefolder_manifest(
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            prefix_uri=args.prefix_uri,
            split=args.split,
            region_name=args.region_name,
            use_cached_manifest=args.use_cached_manifest,
            write_manifest_if_missing=args.write_manifest_if_missing,
            force_rebuild=args.force_rebuild_manifest,
            extra_sample_metadata={
                "transform_name": args.transform_name,
                "simulated_processing_delay_ms": "0.0",
            },
        )
        service.register_dataset(manifest)

        job_id = _open_job(
            service=service,
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            batch_size=args.batch_size,
            lookahead_batches=args.lookahead_batches,
            shuffle=args.shuffle,
            seed=args.seed,
        )

        refresh_times: list[float] = []
        maintain_times: list[float] = []

        for i in range(args.warmup_iterations + args.iterations):
            t0 = time.perf_counter()
            service._refresh_planned_window_if_needed(job_id, force=True)
            refresh_dt = time.perf_counter() - t0

            t1 = time.perf_counter()
            service._maintain_job(job_id)
            maintain_dt = time.perf_counter() - t1

            if i >= args.warmup_iterations:
                refresh_times.append(refresh_dt)
                maintain_times.append(maintain_dt)

        planned = store.get_planned_window(job_id)
        metrics = store.get_job_metrics(job_id)

        print("=== benchmark config ===")
        print(f"dataset_id={args.dataset_id}")
        print(f"dataset_version={args.dataset_version}")
        print(f"prefix_uri={args.prefix_uri}")
        print(f"split={args.split}")
        print(f"region_name={args.region_name}")
        print(f"batch_size={args.batch_size}")
        print(f"lookahead_batches={args.lookahead_batches}")
        print(f"lookahead_default={args.lookahead_default}")
        print(f"lookahead_candidate_window={args.lookahead_candidate_window}")
        print(f"ready_ahead_target={args.ready_ahead_target}")
        print(f"transform_name={args.transform_name}")
        print(f"iterations={args.iterations}")
        print(f"warmup_iterations={args.warmup_iterations}")
        print(f"manifest_samples={len(manifest.samples)}")
        print(f"planned_window_size={len(planned)}")
        print()

        print("=== coordinator maintain stats ===")
        print(_format_stats("refresh_planned_window_if_needed_time_sec", refresh_times))
        print(_format_stats("maintain_job_time_sec", maintain_times))
        print()

        print("=== coordinator state snapshot ===")
        print(f"pending_batch_requests={metrics.pending_batch_requests}")
        print(f"materializations={metrics.materializations}")
        print(f"pending_responses={metrics.pending_responses}")

    finally:
        service.shutdown()


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # VS Code / debug defaults
        class Args:
            dataset_id = "cifar10-s3"
            dataset_version = "v1"
            prefix_uri = "s3://sdl-cifar10"
            split = "train"
            region_name = "us-west-2"

            batch_size = 16
            lookahead_batches = 32
            lookahead_default = 32
            lookahead_candidate_window = 8
            ready_ahead_target = 8

            transform_name = "imagenet_train"

            iterations = 100
            warmup_iterations = 10

            shuffle = True
            seed = 123

            use_cached_manifest = True
            write_manifest_if_missing = True
            force_rebuild_manifest = False

        args = Args()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--dataset-id", required=True)
        parser.add_argument("--dataset-version", default="v1")
        parser.add_argument("--prefix-uri", required=True)
        parser.add_argument("--split", default="train")
        parser.add_argument("--region-name", default=None)

        parser.add_argument("--batch-size", type=int, default=16)
        parser.add_argument("--lookahead-batches", type=int, default=32)
        parser.add_argument("--lookahead-default", type=int, default=32)
        parser.add_argument("--lookahead-candidate-window", type=int, default=8)
        parser.add_argument("--ready-ahead-target", type=int, default=8)

        parser.add_argument("--transform-name", default="imagenet_train")

        parser.add_argument("--iterations", type=int, default=100)
        parser.add_argument("--warmup-iterations", type=int, default=10)

        parser.add_argument("--shuffle", action="store_true")
        parser.add_argument("--seed", type=int, default=123)

        parser.add_argument("--use-cached-manifest", action="store_true")
        parser.add_argument("--write-manifest-if-missing", action="store_true")
        parser.add_argument("--force-rebuild-manifest", action="store_true")
        args = parser.parse_args()

    main(args)