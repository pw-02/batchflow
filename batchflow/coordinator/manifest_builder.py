from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from batchflow.common.models import DatasetManifest, SampleRef
from batchflow.common.s3io import iter_s3_prefix, read_s3_json, write_s3_json

LOGGER = logging.getLogger("batchflow.service")

IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)


def build_demo_manifest(
    *,
    dataset_id: str = "demo-dataset",
    num_shards: int = 8,
    records_per_shard: int = 16,
    source_prefix: str = "memory://demo",
    transform_name: str | None = None,
) -> DatasetManifest:
    samples: list[SampleRef] = []

    for shard_idx in range(num_shards):
        for offset in range(records_per_shard):
            samples.append(
                SampleRef(
                    sample_id=f"{dataset_id}:shard-{shard_idx}:{offset}",
                    source_uri=f"{source_prefix}/shard-{shard_idx}",
                    transform_name=transform_name,
                )
            )

    return DatasetManifest(
        dataset_id=dataset_id,
        samples=samples,
        metadata={
            "source": "demo",
            "storage": "memory",
            "format": "demo",
            "num_shards": num_shards,
            "records_per_shard": records_per_shard,
            "num_samples": len(samples),
        },
    )


def _default_manifest_uri(
    *,
    prefix_uri: str,
    dataset_id: str,
    split: str,
) -> str:
    base = prefix_uri.rstrip("/")
    return f"{base}/batchflow/manifests/{dataset_id}_{split}.manifest.json"


def _manifest_from_payload(payload: dict[str, Any],transform_name: str | None = None,) -> DatasetManifest:
    metadata = dict(payload.get("metadata", {}))
    samples = [
        SampleRef(
            sample_id=str(item["sample_id"]),
            source_uri=str(item["source_uri"]),
            label=int(item["label"]) if item.get("label") is not None else None,
            class_name=str(item["class_name"]) if item.get("class_name") is not None else None,
            transform_name=transform_name,
        )
        for item in payload.get("samples", [])
    ]

    metadata["num_samples"] = len(samples)
    return DatasetManifest(
        dataset_id=str(payload["dataset_id"]),
        samples=samples,
        metadata=metadata,
    )




def _load_manifest_from_s3(
    *,
    manifest_uri: str,
    transform_name: str | None = None,
) -> DatasetManifest | None:
    try:
        payload = read_s3_json(manifest_uri)
    except Exception as exc:
        LOGGER.info(
            "no cached manifest loaded from %s (%s)",
            manifest_uri,
            type(exc).__name__,
        )
        return None

    if not isinstance(payload, dict):
        LOGGER.warning("manifest at %s is not a JSON object", manifest_uri)
        return None

    try:
        manifest = _manifest_from_payload(payload, transform_name=transform_name)
    except Exception:
        LOGGER.exception("failed parsing manifest payload from %s", manifest_uri)
        return None

    LOGGER.info(
        "loaded cached manifest from %s num_samples=%s num_classes=%s",
        manifest_uri,
        manifest.sample_count(),
        manifest.metadata.get("num_classes"),
    )

    return manifest


def _save_manifest_to_s3(
    *,
    manifest: DatasetManifest,
    manifest_uri: str,
) -> None:
    payload = {
        "dataset_id": manifest.dataset_id,
        "metadata": dict(manifest.metadata),
        "samples": [
            {
                "sample_id": sample.sample_id,
                "source_uri": sample.source_uri,
                "label": sample.label,
                "class_name": sample.class_name,
                # transform_name intentionally not saved.
            }
            for sample in manifest.samples
        ],
    }

    write_s3_json(manifest_uri, payload)


def build_s3_imagefolder_manifest(
    *,
    dataset_id: str,
    prefix_uri: str,
    split: str = "train",
    extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
    transform_name: str | None = None,
    manifest_uri: str | None = None,
    use_cached_manifest: bool = True,
    write_manifest_if_missing: bool = True,
    force_rebuild: bool = False,
) -> DatasetManifest:
    base = prefix_uri.rstrip("/")
    split_prefix = f"{base}/{split}/"

    manifest_uri = manifest_uri or _default_manifest_uri(
        prefix_uri=prefix_uri,
        dataset_id=dataset_id,
        split=split,
    )

    if use_cached_manifest and not force_rebuild:
        LOGGER.info("checking for cached manifest at %s", manifest_uri)

        cached = _load_manifest_from_s3(
            manifest_uri=manifest_uri,
            transform_name=transform_name,
        )
        if cached is not None:
            return cached

    LOGGER.info("building manifest from S3 image folder prefix %s", split_prefix)

    extensions_lower = tuple(ext.lower() for ext in extensions)

    uri_class_pairs: list[tuple[str, str]] = []
    class_names: set[str] = set()

    for uri in iter_s3_prefix(split_prefix):
        if not uri.lower().endswith(extensions_lower):
            continue

        if not uri.startswith(split_prefix):
            continue

        relative_path = uri[len(split_prefix):]
        slash_index = relative_path.find("/")

        if slash_index <= 0:
            continue

        class_name = relative_path[:slash_index].strip()
        if not class_name:
            continue

        class_names.add(class_name)
        uri_class_pairs.append((uri, class_name))

    if not uri_class_pairs:
        raise ValueError(
            f"no image files found under {split_prefix} "
            f"with extensions={extensions}"
        )

    sorted_class_names = sorted(class_names)
    class_to_idx = {
        class_name: idx
        for idx, class_name in enumerate(sorted_class_names)
    }

    samples = [
        SampleRef(
            sample_id=f"{dataset_id}:{split}:{index}",
            source_uri=uri,
            label=class_to_idx[class_name],
            class_name=class_name,
            transform_name=transform_name,
        )
        for index, (uri, class_name) in enumerate(uri_class_pairs)
    ]

    manifest = DatasetManifest(
        dataset_id=dataset_id,
        samples=samples,
        metadata={
            "storage": "s3",
            "format": "image_folder",
            "prefix_uri": prefix_uri,
            "split": split,
            "num_samples": len(samples),
            "num_classes": len(class_to_idx),
            "class_names": sorted_class_names,
            "class_to_idx": class_to_idx,
            "manifest_uri": manifest_uri,
        },
    )

    if write_manifest_if_missing:
        LOGGER.info(
            "saving manifest to %s num_samples=%s num_classes=%s",
            manifest_uri,
            manifest.sample_count(),
            manifest.metadata.get("num_classes"),
        )

        try:
            _save_manifest_to_s3(
                manifest=manifest,
                manifest_uri=manifest_uri,
            )
        except Exception:
            LOGGER.exception("failed to save manifest to %s", manifest_uri)

    return manifest