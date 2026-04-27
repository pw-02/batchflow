"""
Benchmark: coordinator GetNextBatch over gRPC

This script benchmarks coordinatorService.GetNextBatch through the actual gRPC
layer, so you can compare:

- in-process coordinator hot path
vs
- gRPC + protobuf + server dispatch + coordinator logic

It supports:
- READY case: next batch already has a ready handle
- PENDING case: next batch exists but is not ready

Why this exists
---------------
If the in-process coordinator benchmark is fast but end-to-end coordinator wait is
still high, this script helps determine whether the control-plane cost is
coming from gRPC overhead versus true coordinator-side compute.
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any

import grpc

from batchflow.common.models import (
    CacheEntry,
    CacheStatus,
    StorageClass,
)
from batchflow.generated import batchflow_pb2, batchflow_pb2_grpc
from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator, build_demo_manifest
from batchflow.coordinator.grpc_service import serve_grpc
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


def _build_service_and_server(
    *,
    host: str,
    port: int,
    lookahead_default: int,
    lookahead_candidate_window: int,
    ready_ahead_target: int,
) -> tuple[coordinatorService, coordinatorStore, grpc.Server]:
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
    server = serve_grpc(service, host=host, port=port, max_workers=4)
    return service, store, server


def _open_demo_job(
    *,
    service: coordinatorService,
    dataset_id: str,
    dataset_version: str,
    batch_size: int,
    lookahead_batches: int,
    shuffle: bool,
    seed: int,
) -> str:
    manifest = build_demo_manifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        num_shards=8,
        records_per_shard=64,
        source_prefix="memory://demo",
    )
    service.register_dataset(manifest)

    resp = service.open_job(
        OpenJobRequest(
            job_id="",
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            pipeline_id="coordinator-grpc-bench-pipeline",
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


def _prime_ready_next_batch(
    *,
    service: coordinatorService,
    store: coordinatorStore,
    job_id: str,
) -> None:
    job = store.get_job(job_id)
    spec = store.get_batch_spec(job_id, job.cursor.next_batch_index)
    if spec is None:
        service._maintain_job(job_id)
        spec = store.get_batch_spec(job_id, job.cursor.next_batch_index)
    if spec is None:
        raise RuntimeError("could not find next batch spec to prime")

    entry = CacheEntry(
        cache_key=spec.cache_key,
        status=CacheStatus.READY,
        storage_class=StorageClass.TRANSIENT,
        location="grpc://127.0.0.1:60061",
        size_bytes=1024,
        worker_id="bench-worker",
        expires_at_ms=0,
        metadata={
            "fetch_host": "127.0.0.1",
            "fetch_port": "60061",
            "fetch_key": spec.batch_id,
            "payload_format": "json_rows_v1",
        },
    )
    handle = service.scheduler.build_ready_handle(spec=spec, entry=entry)
    store.put_cache_entry(entry)
    store.put_batch_handle(spec.batch_id, handle)


def _prime_pending_next_batch(
    *,
    service: coordinatorService,
    store: coordinatorStore,
    job_id: str,
) -> None:
    service._maintain_job(job_id)
    job = store.get_job(job_id)
    spec = store.get_batch_spec(job_id, job.cursor.next_batch_index)
    if spec is None:
        raise RuntimeError("could not find next batch spec to leave pending")

    store.del_batch_handle(spec.batch_id)
    store.del_cache_entry(spec.cache_key)


def _benchmark_get_next_batch_grpc(
    *,
    coordinator_addr: str,
    job_id: str,
    iterations: int,
    warmup_iterations: int,
) -> list[float]:
    channel = grpc.insecure_channel(
        coordinator_addr,
        options=[
            ("grpc.max_send_message_length", 64 * 1024 * 1024),
            ("grpc.max_receive_message_length", 64 * 1024 * 1024),
        ],
    )
    stub = batchflow_pb2_grpc.coordinatorServiceStub(channel)

    try:
        timings: list[float] = []

        for i in range(warmup_iterations + iterations):
            t0 = time.perf_counter()
            _resp = stub.GetNextBatch(
                batchflow_pb2.GetNextBatchRequest(job_id=job_id),
                timeout=5.0,
            )
            dt = time.perf_counter() - t0

            if i >= warmup_iterations:
                timings.append(dt)

        return timings
    finally:
        channel.close()


def main(args: Any) -> None:
    coordinator_addr = f"{args.host}:{args.port}"

    service, store, server = _build_service_and_server(
        host=args.host,
        port=args.port,
        lookahead_default=args.lookahead_default,
        lookahead_candidate_window=args.lookahead_candidate_window,
        ready_ahead_target=args.ready_ahead_target,
    )

    try:
        job_id = _open_demo_job(
            service=service,
            dataset_id="coordinator-grpc-bench-dataset",
            dataset_version="v1",
            batch_size=args.batch_size,
            lookahead_batches=args.lookahead_batches,
            shuffle=True,
            seed=123,
        )

        print("=== benchmark config ===")
        print(f"coordinator_addr={coordinator_addr}")
        print(f"iterations={args.iterations}")
        print(f"warmup_iterations={args.warmup_iterations}")
        print(f"batch_size={args.batch_size}")
        print(f"lookahead_batches={args.lookahead_batches}")
        print(f"lookahead_default={args.lookahead_default}")
        print(f"lookahead_candidate_window={args.lookahead_candidate_window}")
        print(f"ready_ahead_target={args.ready_ahead_target}")
        print(f"run_ready_case={args.run_ready_case}")
        print(f"run_pending_case={args.run_pending_case}")

        if args.run_ready_case:
            _prime_ready_next_batch(service=service, store=store, job_id=job_id)
            ready_times = _benchmark_get_next_batch_grpc(
                coordinator_addr=coordinator_addr,
                job_id=job_id,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations,
            )
            print()
            print("=== READY CASE (gRPC) ===")
            print(_format_stats("grpc_get_next_batch_time_sec", ready_times))

        if args.run_pending_case:
            _prime_pending_next_batch(service=service, store=store, job_id=job_id)
            pending_times = _benchmark_get_next_batch_grpc(
                coordinator_addr=coordinator_addr,
                job_id=job_id,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations,
            )
            print()
            print("=== PENDING CASE (gRPC) ===")
            print(_format_stats("grpc_get_next_batch_time_sec", pending_times))

    finally:
        try:
            service.shutdown()
        except Exception:
            pass
        server.stop(0)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # VS Code / debug defaults
        class Args:
            host = "127.0.0.1"
            port = 50051

            iterations = 1000
            warmup_iterations = 100

            batch_size = 16
            lookahead_batches = 32
            lookahead_default = 32
            lookahead_candidate_window = 8
            ready_ahead_target = 8

            run_ready_case = True
            run_pending_case = True

        args = Args()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--host", default="127.0.0.1")
        parser.add_argument("--port", type=int, default=50051)

        parser.add_argument("--iterations", type=int, default=1000)
        parser.add_argument("--warmup-iterations", type=int, default=100)

        parser.add_argument("--batch-size", type=int, default=16)
        parser.add_argument("--lookahead-batches", type=int, default=32)
        parser.add_argument("--lookahead-default", type=int, default=32)
        parser.add_argument("--lookahead-candidate-window", type=int, default=8)
        parser.add_argument("--ready-ahead-target", type=int, default=8)

        parser.add_argument("--run-ready-case", action="store_true")
        parser.add_argument("--run-pending-case", action="store_true")
        args = parser.parse_args()

        if not (args.run_ready_case or args.run_pending_case):
            args.run_ready_case = True
            args.run_pending_case = True

    main(args)