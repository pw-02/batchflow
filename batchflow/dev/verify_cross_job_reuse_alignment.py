from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

from batchflow.coordinator.batch_coordinator import RollingBatchcoordinator
from batchflow.coordinator.manifest_builder import build_demo_manifest, build_s3_imagefolder_manifest
from batchflow.coordinator.scheduler import BatchflowScheduler, SchedulerConfig
from batchflow.coordinator.service import OpenJobRequest, coordinatorService
from batchflow.coordinator.store import coordinatorStore


@dataclass
class BatchSignature:
    batch_index: int
    sample_ids: tuple[str, ...]
    transform_seed: int
    cache_key: str


def _build_service() -> tuple[coordinatorService, coordinatorStore]:
    store = coordinatorStore()
    batch_coordinator = RollingBatchcoordinator(lookahead_default=64)
    scheduler = BatchflowScheduler(
        SchedulerConfig(
            lookahead_candidate_window=8,
            reusable_reuse_threshold=1.0,
            reusable_cost_threshold=8.0,
            ready_ahead_target=8,
        )
    )
    service = coordinatorService(
        store=store,
        batch_coordinator=batch_coordinator,
        scheduler=scheduler,
    )
    return service, store


def _register_manifest(
    *,
    service: coordinatorService,
    args: Any,
) -> None:
    if args.manifest_source == "demo":
        manifest = build_demo_manifest(
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            num_shards=args.num_shards,
            records_per_shard=args.records_per_shard,
            source_prefix="memory://demo",
        )
    elif args.manifest_source == "s3":
        manifest = build_s3_imagefolder_manifest(
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            prefix_uri=args.prefix_uri,
            split=args.split,
            region_name=args.region_name,
            use_cached_manifest=True,
            write_manifest_if_missing=True,
            force_rebuild=False,
            extra_sample_metadata={
                "transform_name": args.transform_name,
                "simulated_processing_delay_ms": "0.0",
            },
        )
    else:
        raise ValueError(f"unknown manifest_source={args.manifest_source}")

    service.register_dataset(manifest)


def _open_job(
    *,
    service: coordinatorService,
    job_id: str,
    args: Any,
    seed: int,
) -> str:
    resp = service.open_job(
        OpenJobRequest(
            job_id=job_id,
            dataset_id=args.dataset_id,
            dataset_version=args.dataset_version,
            pipeline_id=args.pipeline_id,
            pipeline_version=args.pipeline_version,
            epoch=args.epoch,
            rank=args.rank,
            world_size=args.world_size,
            batch_size=args.batch_size,
            drop_last=args.drop_last,
            shuffle=args.shuffle,
            seed=seed,
            lookahead_batches=args.lookahead_batches,
            metadata={},
        )
    )
    return resp.job_id


def _collect_signatures(
    *,
    store: coordinatorStore,
    job_id: str,
    num_batches: int,
) -> list[BatchSignature]:
    job = store.get_job(job_id)
    planned = store.get_planned_window(job_id)

    if len(planned) < num_batches:
        raise RuntimeError(
            f"planned window too short for job_id={job_id}: "
            f"have={len(planned)} need={num_batches}"
        )

    out: list[BatchSignature] = []
    for spec in planned[:num_batches]:
        out.append(
            BatchSignature(
                batch_index=spec.batch_index,
                sample_ids=tuple(sample.sample_id for sample in spec.ordered_samples),
                transform_seed=int(spec.transform_seed),
                cache_key=str(spec.cache_key),
            )
        )

    # sanity
    expected_indices = list(range(job.cursor.next_batch_index, job.cursor.next_batch_index + num_batches))
    actual_indices = [x.batch_index for x in out]
    if actual_indices != expected_indices:
        raise RuntimeError(
            f"unexpected batch indices for job_id={job_id}: "
            f"expected={expected_indices} actual={actual_indices}"
        )

    return out


def _compare_jobs(
    *,
    all_signatures: dict[str, list[BatchSignature]],
) -> None:
    job_ids = list(all_signatures.keys())
    ref_job_id = job_ids[0]
    ref = all_signatures[ref_job_id]

    print("=== cross-job comparison ===")
    print(f"reference_job={ref_job_id}")
    print()

    all_match = True

    for other_job_id in job_ids[1:]:
        other = all_signatures[other_job_id]

        sample_ids_match = all(
            ref[i].sample_ids == other[i].sample_ids
            for i in range(len(ref))
        )
        transform_seed_match = all(
            ref[i].transform_seed == other[i].transform_seed
            for i in range(len(ref))
        )
        cache_key_match = all(
            ref[i].cache_key == other[i].cache_key
            for i in range(len(ref))
        )
        batch_index_match = all(
            ref[i].batch_index == other[i].batch_index
            for i in range(len(ref))
        )

        this_match = (
            sample_ids_match
            and transform_seed_match
            and cache_key_match
            and batch_index_match
        )
        all_match = all_match and this_match

        print(f"{ref_job_id} vs {other_job_id}")
        print(f"  batch_index_match      = {batch_index_match}")
        print(f"  sample_ids_match       = {sample_ids_match}")
        print(f"  transform_seed_match   = {transform_seed_match}")
        print(f"  cache_key_match        = {cache_key_match}")
        print(f"  overall_match          = {this_match}")
        print()

    print(f"FINAL_OVERALL_MATCH={all_match}")


def _print_preview(
    *,
    all_signatures: dict[str, list[BatchSignature]],
    preview_batches: int,
) -> None:
    print("=== preview ===")
    for job_id, sigs in all_signatures.items():
        print(f"job_id={job_id}")
        for sig in sigs[:preview_batches]:
            short_sample_ids = list(sig.sample_ids[:4])
            print(
                f"  batch_index={sig.batch_index} "
                f"transform_seed={sig.transform_seed} "
                f"cache_key={sig.cache_key[:16]}... "
                f"sample_ids[:4]={short_sample_ids}"
            )
        print()


def main(args: Any) -> None:
    service, store = _build_service()
    try:
        _register_manifest(service=service, args=args)

        job_ids: list[str] = []
        for i in range(args.num_jobs):
            if args.vary_seed_per_job:
                seed = args.seed + i
            else:
                seed = args.seed

            job_id = _open_job(
                service=service,
                job_id=f"verify-job-{i}",
                args=args,
                seed=seed,
            )
            job_ids.append(job_id)

        # Ensure the maintainer has filled the planned windows.
        for job_id in job_ids:
            service._refresh_planned_window_if_needed(job_id, force=True)

        all_signatures: dict[str, list[BatchSignature]] = {}
        for job_id in job_ids:
            all_signatures[job_id] = _collect_signatures(
                store=store,
                job_id=job_id,
                num_batches=args.num_batches_to_compare,
            )

        print("=== config ===")
        print(f"manifest_source={args.manifest_source}")
        print(f"dataset_id={args.dataset_id}")
        print(f"dataset_version={args.dataset_version}")
        print(f"pipeline_id={args.pipeline_id}")
        print(f"pipeline_version={args.pipeline_version}")
        print(f"epoch={args.epoch}")
        print(f"rank={args.rank}")
        print(f"world_size={args.world_size}")
        print(f"batch_size={args.batch_size}")
        print(f"drop_last={args.drop_last}")
        print(f"shuffle={args.shuffle}")
        print(f"seed={args.seed}")
        print(f"num_jobs={args.num_jobs}")
        print(f"vary_seed_per_job={args.vary_seed_per_job}")
        print(f"num_batches_to_compare={args.num_batches_to_compare}")
        print()

        _print_preview(
            all_signatures=all_signatures,
            preview_batches=min(args.preview_batches, args.num_batches_to_compare),
        )
        _compare_jobs(all_signatures=all_signatures)

    finally:
        service.shutdown()


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        # VS Code / debug defaults
        class Args:
            manifest_source = "demo"   # "demo" or "s3"

            dataset_id = "demo-dataset"
            dataset_version = "v1"
            pipeline_id = "demo-pipeline"
            pipeline_version = "v1"

            # demo-only
            num_shards = 8
            records_per_shard = 64

            # s3-only
            prefix_uri = "s3://sdl-cifar10"
            split = "train"
            region_name = "us-west-2"
            transform_name = "imagenet_train"

            epoch = 0
            rank = 0
            world_size = 1
            batch_size = 16
            drop_last = False
            shuffle = True
            seed = 123
            lookahead_batches = 64

            num_jobs = 3
            num_batches_to_compare = 8
            preview_batches = 3

            # set True as a negative-control test;
            # then jobs should NOT align
            vary_seed_per_job = False

        args = Args()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("--manifest-source", choices=["demo", "s3"], default="demo")

        parser.add_argument("--dataset-id", default="demo-dataset")
        parser.add_argument("--dataset-version", default="v1")
        parser.add_argument("--pipeline-id", default="demo-pipeline")
        parser.add_argument("--pipeline-version", default="v1")

        parser.add_argument("--num-shards", type=int, default=8)
        parser.add_argument("--records-per-shard", type=int, default=64)

        parser.add_argument("--prefix-uri", default="s3://sdl-cifar10")
        parser.add_argument("--split", default="train")
        parser.add_argument("--region-name", default="us-west-2")
        parser.add_argument("--transform-name", default="imagenet_train")

        parser.add_argument("--epoch", type=int, default=0)
        parser.add_argument("--rank", type=int, default=0)
        parser.add_argument("--world-size", type=int, default=1)
        parser.add_argument("--batch-size", type=int, default=16)
        parser.add_argument("--drop-last", action="store_true")
        parser.add_argument("--shuffle", action="store_true")
        parser.add_argument("--seed", type=int, default=123)
        parser.add_argument("--lookahead-batches", type=int, default=64)

        parser.add_argument("--num-jobs", type=int, default=3)
        parser.add_argument("--num-batches-to-compare", type=int, default=8)
        parser.add_argument("--preview-batches", type=int, default=3)
        parser.add_argument("--vary-seed-per-job", action="store_true")
        args = parser.parse_args()

    main(args)