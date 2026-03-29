from __future__ import annotations

import logging
from typing import List

from batchflow.common.s3io import iter_s3_prefix, read_s3_json, write_s3_json
from batchflow.common.models import DatasetManifest, SampleRef

LOGGER = logging.getLogger("batchflow.planner.manifest_builder")


def build_demo_manifest(
    *,
    dataset_id: str = "demo-dataset",
    dataset_version: str = "v1",
    num_shards: int = 8,
    records_per_shard: int = 16,
    source_prefix: str = "memory://demo",
) -> DatasetManifest:
    samples: List[SampleRef] = []
    for shard_idx in range(num_shards):
        shard_id = f"shard-{shard_idx}"
        source_uri = f"{source_prefix}/{shard_id}"
        for offset in range(records_per_shard):
            samples.append(
                SampleRef(
                    sample_id=f"{dataset_id}:{dataset_version}:{shard_id}:{offset}",
                    shard_id=shard_id,
                    offset=offset,
                    source_uri=source_uri,
                    metadata={},
                )
            )

    return DatasetManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        samples=samples,
        metadata={
            "num_shards": num_shards,
            "records_per_shard": records_per_shard,
        },
    )


def _default_manifest_uri(
    prefix_uri: str,
    dataset_id: str,
    dataset_version: str,
    split: str,
) -> str:
    base = prefix_uri.rstrip("/")
    return f"{base}/_batchflow/manifests/{dataset_id}/{dataset_version}/{split}.manifest.json"


def _manifest_to_payload(manifest: DatasetManifest) -> dict:
    return {
        "dataset_id": manifest.dataset_id,
        "dataset_version": manifest.dataset_version,
        "metadata": dict(manifest.metadata),
        "samples": [
            {
                "sample_id": s.sample_id,
                "shard_id": s.shard_id,
                "offset": s.offset,
                "source_uri": s.source_uri,
                "metadata": dict(s.metadata),
            }
            for s in manifest.samples
        ],
    }


def _manifest_from_payload(payload: dict) -> DatasetManifest:
    samples = [
        SampleRef(
            sample_id=item["sample_id"],
            shard_id=item["shard_id"],
            offset=int(item["offset"]),
            source_uri=item["source_uri"],
            metadata=dict(item.get("metadata", {})),
        )
        for item in payload["samples"]
    ]

    return DatasetManifest(
        dataset_id=payload["dataset_id"],
        dataset_version=payload["dataset_version"],
        samples=samples,
        metadata=dict(payload.get("metadata", {})),
    )


def _load_manifest_from_s3(
    *,
    manifest_uri: str,
    region_name: str | None = None,
) -> DatasetManifest | None:
    try:
        payload = read_s3_json(manifest_uri, region_name=region_name)
    except Exception:
        return None

    if not isinstance(payload, dict):
        return None

    return _manifest_from_payload(payload)


def _save_manifest_to_s3(
    *,
    manifest: DatasetManifest,
    manifest_uri: str,
    region_name: str | None = None,
) -> None:
    write_s3_json(
        manifest_uri,
        _manifest_to_payload(manifest),
        region_name=region_name,
    )


def build_s3_imagefolder_manifest(
    *,
    dataset_id: str,
    dataset_version: str,
    prefix_uri: str,
    split: str = "train",
    region_name: str | None = None,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPEG"),
    manifest_uri: str | None = None,
    use_cached_manifest: bool = True,
    write_manifest_if_missing: bool = True,
    force_rebuild: bool = False,
    extra_sample_metadata: dict[str, str] | None = None,
) -> DatasetManifest:
    base = prefix_uri.rstrip("/")
    split_prefix = f"{base}/{split}/"
    manifest_uri = manifest_uri or _default_manifest_uri(
        prefix_uri,
        dataset_id,
        dataset_version,
        split,
    )

    if use_cached_manifest and not force_rebuild:
        LOGGER.info(f"checking for existing manifest at {manifest_uri}...")
        cached = _load_manifest_from_s3(
            manifest_uri=manifest_uri,
            region_name=region_name,
        )
        if cached is not None:
            return cached
        
    LOGGER.info(f"building manifest from S3 prefix {split_prefix}...")
    normalized_exts = tuple(ext.lower() for ext in extensions)

    uris: list[tuple[str, str]] = []
    class_names: set[str] = set()

    for uri in iter_s3_prefix(split_prefix, region_name=region_name):
        if not uri.lower().endswith(normalized_exts):
            continue

        if not uri.startswith(split_prefix):
            continue

        relative_path = uri[len(split_prefix):]
        parts = relative_path.split("/", 2)

        if len(parts) < 2:
            continue

        class_name = parts[0]
        if not class_name:
            continue

        class_names.add(class_name)
        uris.append((uri, class_name))

    class_to_idx = {name: idx for idx, name in enumerate(sorted(class_names))}

    samples: List[SampleRef] = []
    for i, (uri, class_name) in enumerate(uris):
        samples.append(
            SampleRef(
                sample_id=f"{dataset_id}:{dataset_version}:{split}:{i}",
                shard_id=split,
                offset=i,
                source_uri=uri,
                metadata={
                    "storage": "s3",
                    "format": "image",
                    "split": split,
                    "class_name": class_name,
                    "label": str(class_to_idx[class_name]),
                    **(extra_sample_metadata or {}),
                },
            )
        )

    manifest = DatasetManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        samples=samples,
        metadata={
            "source": "s3-imagefolder",
            "prefix_uri": prefix_uri,
            "split": split,
            "region_name": region_name or "",
            "num_classes": len(class_to_idx),
            "manifest_uri": manifest_uri,
        },
    )

    if write_manifest_if_missing:
        LOGGER.info(f"saving manifest to {manifest_uri}...")
        try:
            _save_manifest_to_s3(
                manifest=manifest,
                manifest_uri=manifest_uri,
                region_name=region_name,
            )
        except Exception:
            LOGGER.exception(f"failed to save manifest to {manifest_uri}")

    return manifest