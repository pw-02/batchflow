from __future__ import annotations

import logging
from typing import Any

from batchflow.common.models import DatasetManifest, SampleRef
from batchflow.common.s3io import iter_s3_prefix, read_s3_json, write_s3_json

LOGGER = logging.getLogger("batchflow.coordinator.manifest_builder")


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
    dataset_version: str = "v1",
    num_shards: int = 8,
    records_per_shard: int = 16,
    source_prefix: str = "memory://demo",
) -> DatasetManifest:
    samples: list[SampleRef] = []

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
                    metadata={
                        "storage": "memory",
                        "format": "demo",
                    },
                )
            )

    return DatasetManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        samples=samples,
        num_classes=None,
        num_samples=len(samples),
        metadata={
            "source": "demo",
            "num_shards": num_shards,
            "records_per_shard": records_per_shard,
            "num_samples": len(samples),
        },
    )


def _default_manifest_uri(
    *,
    prefix_uri: str,
    dataset_id: str,
    dataset_version: str,
    split: str,
) -> str:
    base = prefix_uri.rstrip("/")
    return (
        f"{base}/_batchflow/manifests/"
        f"{dataset_id}/{dataset_version}/{split}.manifest.json"
    )


def _as_int(value: Any) -> int | None:
    if value is None:
        return None

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _infer_num_classes(samples: list[SampleRef]) -> int | None:
    labels: set[int] = set()
    class_names: set[str] = set()

    for sample in samples:
        label = sample.metadata.get("label")
        if label is not None:
            try:
                labels.add(int(label))
            except (TypeError, ValueError):
                pass

        class_name = sample.metadata.get("class_name")
        if class_name:
            class_names.add(str(class_name))

    if class_names:
        return len(class_names)

    if labels:
        return len(labels)

    return None


def _manifest_from_payload(payload: dict[str, Any]) -> DatasetManifest:
    metadata = dict(payload.get("metadata", {}))
    sample_payloads = payload.get("samples", [])

    samples = [
        SampleRef(
            sample_id=str(item["sample_id"]),
            shard_id=str(item["shard_id"]),
            offset=int(item["offset"]),
            source_uri=str(item["source_uri"]),
            metadata=dict(item.get("metadata", {})),
        )
        for item in sample_payloads
    ]

    num_samples = (
        _as_int(payload.get("num_samples"))
        or _as_int(metadata.get("num_samples"))
        or len(samples)
    )

    num_classes = _as_int(payload.get("num_classes"))
    if num_classes is None:
        num_classes = _as_int(metadata.get("num_classes"))

    if num_classes is None:
        class_to_idx = metadata.get("class_to_idx")
        if isinstance(class_to_idx, dict):
            num_classes = len(class_to_idx)

    if num_classes is None:
        class_names = metadata.get("class_names")
        if isinstance(class_names, list):
            num_classes = len(class_names)

    if num_classes is None:
        num_classes = _infer_num_classes(samples)

    metadata["num_samples"] = num_samples
    if num_classes is not None:
        metadata["num_classes"] = num_classes

    return DatasetManifest(
        dataset_id=str(payload["dataset_id"]),
        dataset_version=str(payload["dataset_version"]),
        samples=samples,
        num_classes=num_classes,
        num_samples=num_samples,
        metadata=metadata,
    )


def _load_manifest_from_s3(
    *,
    manifest_uri: str,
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
        manifest = _manifest_from_payload(payload)
    except Exception:
        LOGGER.exception("failed parsing manifest payload from %s", manifest_uri)
        return None

    LOGGER.info(
        "loaded cached manifest from %s num_samples=%s num_classes=%s",
        manifest_uri,
        manifest.num_samples,
        manifest.num_classes,
    )
    return manifest


def _save_manifest_to_s3(
    *,
    manifest: DatasetManifest,
    manifest_uri: str,
) -> None:
    payload = {
        "dataset_id": manifest.dataset_id,
        "dataset_version": manifest.dataset_version,
        "num_classes": manifest.num_classes,
        "num_samples": manifest.num_samples,
        "metadata": dict(manifest.metadata),
        "samples": [
            {
                "sample_id": sample.sample_id,
                "shard_id": sample.shard_id,
                "offset": sample.offset,
                "source_uri": sample.source_uri,
                "metadata": dict(sample.metadata),
            }
            for sample in manifest.samples
        ],
    }

    write_s3_json(manifest_uri, payload)


def _is_image_uri(uri: str, extensions: tuple[str, ...]) -> bool:
    normalized_uri = uri.lower()
    normalized_extensions = tuple(ext.lower() for ext in extensions)
    return normalized_uri.endswith(normalized_extensions)


def build_s3_imagefolder_manifest(
    *,
    dataset_id: str,
    dataset_version: str,
    prefix_uri: str,
    split: str = "train",
    extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
    transform_name: str | None = None,
    manifest_uri: str | None = None,
    use_cached_manifest: bool = True,
    write_manifest_if_missing: bool = True,
    force_rebuild: bool = False,
    extra_sample_metadata: dict[str, str] | None = None,
) -> DatasetManifest:
    base = prefix_uri.rstrip("/")
    split_prefix = f"{base}/{split}/"

    manifest_uri = manifest_uri or _default_manifest_uri(
        prefix_uri=prefix_uri,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        split=split,
    )

    if use_cached_manifest and not force_rebuild:
        LOGGER.info("checking for cached manifest at %s", manifest_uri)

        cached = _load_manifest_from_s3(
            manifest_uri=manifest_uri,
        )
        if cached is not None:
            return cached

    LOGGER.info("building manifest from S3 prefix %s", split_prefix)

    uri_class_pairs: list[tuple[str, str]] = []
    class_names: set[str] = set()

    for uri in iter_s3_prefix(split_prefix):
        if not _is_image_uri(uri, extensions):
            continue

        if not uri.startswith(split_prefix):
            continue

        relative_path = uri[len(split_prefix) :]
        parts = relative_path.split("/", 2)

        if len(parts) < 2:
            continue

        class_name = parts[0].strip()
        if not class_name:
            continue

        class_names.add(class_name)
        uri_class_pairs.append((uri, class_name))

    uri_class_pairs.sort(key=lambda item: item[0])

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

    transform_value = transform_name or ""
    extra_metadata = extra_sample_metadata or {}

    samples: list[SampleRef] = []

    for index, (uri, class_name) in enumerate(uri_class_pairs):
        metadata = {
            "storage": "s3",
            "format": "image",
            "split": split,
            "class_name": class_name,
            "label": str(class_to_idx[class_name]),

            # Keep both for compatibility while code transitions.
            "transform": transform_value,
            "transform_name": transform_value,
        }
        metadata.update(extra_metadata)

        samples.append(
            SampleRef(
                sample_id=f"{dataset_id}:{dataset_version}:{split}:{index}",
                shard_id=split,
                offset=index,
                source_uri=uri,
                metadata=metadata,
            )
        )

    manifest = DatasetManifest(
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        samples=samples,
        num_classes=len(class_to_idx),
        num_samples=len(samples),
        metadata={
            "source": "s3-imagefolder",
            "prefix_uri": prefix_uri,
            "split": split,
            "num_samples": len(samples),
            "num_classes": len(class_to_idx),
            "class_names": sorted_class_names,
            "class_to_idx": class_to_idx,
            "manifest_uri": manifest_uri,
            "transform": transform_value,
            "transform_name": transform_value,
        },
    )

    if write_manifest_if_missing:
        LOGGER.info(
            "saving manifest to %s num_samples=%s num_classes=%s",
            manifest_uri,
            manifest.num_samples,
            manifest.num_classes,
        )

        try:
            _save_manifest_to_s3(
                manifest=manifest,
                manifest_uri=manifest_uri,
            )
        except Exception:
            LOGGER.exception("failed to save manifest to %s", manifest_uri)

    return manifest