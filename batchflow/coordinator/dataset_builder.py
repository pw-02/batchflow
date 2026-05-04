from __future__ import annotations

import logging
from typing import Any

from batchflow.common.core import Dataset, Sample
from batchflow.common.payload_formats import PayloadFormat
from batchflow.common.s3io import iter_s3_prefix, read_s3_json, write_s3_json

LOGGER = logging.getLogger("batchflow.service")

IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)


def build_synthetic_json_dataset(
    *,
    dataset_id: str = "synthetic-json-dataset",
    num_samples: int = 100,
    prefix_uri: str = "memory://synthetic",
    batch_size: int,
    transform_name: str | None = None,
    drop_last: bool = False,
    shuffle: bool = True,
    seed: int = 0,
) -> Dataset:
    return _build_synthetic_dataset(
        dataset_id=dataset_id,
        num_samples=num_samples,
        prefix_uri=prefix_uri,
        batch_size=batch_size,
        transform_name=transform_name,
        drop_last=drop_last,
        shuffle=shuffle,
        seed=seed,
        dataset_format="synthetic_json",
        payload_format=PayloadFormat.JSON_RECORDS,
        extra_metadata={},
    )


def build_synthetic_torch_dataset(
    *,
    dataset_id: str = "synthetic-torch-dataset",
    num_samples: int = 100,
    prefix_uri: str = "memory://synthetic",
    batch_size: int,
    feature_shape: tuple[int, ...] = (128,),
    num_classes: int = 10,
    transform_name: str | None = None,
    drop_last: bool = False,
    shuffle: bool = True,
    seed: int = 0,
) -> Dataset:
    if not feature_shape:
        raise ValueError("feature_shape must be non-empty")

    if any(dim <= 0 for dim in feature_shape):
        raise ValueError(f"feature_shape dimensions must be > 0, got {feature_shape}")

    if num_classes <= 0:
        raise ValueError(f"num_classes must be > 0, got {num_classes}")

    return _build_synthetic_dataset(
        dataset_id=dataset_id,
        num_samples=num_samples,
        prefix_uri=prefix_uri,
        batch_size=batch_size,
        transform_name=transform_name,
        drop_last=drop_last,
        shuffle=shuffle,
        seed=seed,
        dataset_format="synthetic_torch",
        payload_format=PayloadFormat.TORCH_BATCH,
        extra_metadata={
            "feature_shape": list(feature_shape),
            "num_classes": num_classes,
        },
    )


def _build_synthetic_dataset(
    *,
    dataset_id: str,
    num_samples: int,
    prefix_uri: str,
    batch_size: int,
    transform_name: str | None,
    drop_last: bool,
    shuffle: bool,
    seed: int,
    dataset_format: str,
    payload_format: PayloadFormat,
    extra_metadata: dict[str, Any],
) -> Dataset:
    if num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    normalized_prefix_uri = prefix_uri.rstrip("/")

    samples = [
        Sample(
            sample_id=str(index),
            source_uri=f"{normalized_prefix_uri}/sample-{index}",
            transform_name=transform_name,
        )
        for index in range(num_samples)
    ]

    return Dataset(
        dataset_id=dataset_id,
        samples=samples,
        batch_size=batch_size,
        payload_format=payload_format,
        dataset_format=dataset_format,
        drop_last=drop_last,
        shuffle=shuffle,
        seed=seed,
        transform_name=transform_name,
        metadata={
            "source": "synthetic",
            "storage": "memory",
            "num_samples": len(samples),
            "prefix_uri": normalized_prefix_uri,
            **extra_metadata,
        },
    )


def build_s3_imagefolder_dataset(
    *,
    dataset_id: str,
    prefix_uri: str,
    batch_size: int,
    split: str = "train",
    extensions: tuple[str, ...] = IMAGE_EXTENSIONS,
    transform_name: str | None = None,
    drop_last: bool = False,
    shuffle: bool = True,
    seed: int = 0,
    manifest_uri: str | None = None,
    use_cached_manifest: bool = True,
    write_manifest_if_missing: bool = True,
    force_rebuild: bool = False,
) -> Dataset:
    base = prefix_uri.rstrip("/")
    split_prefix = f"{base}/{split}/"

    manifest_uri = manifest_uri or _default_manifest_uri(
        prefix_uri=prefix_uri,
        dataset_id=dataset_id,
        split=split,
    )

    if use_cached_manifest and not force_rebuild:
        cached = _load_dataset_from_s3(
            manifest_uri=manifest_uri,
            batch_size=batch_size,
            transform_name=transform_name,
            drop_last=drop_last,
            shuffle=shuffle,
            seed=seed,
            default_payload_format=PayloadFormat.TORCH_BATCH,
            default_dataset_format="image_folder",
        )
        if cached is not None:
            return cached

    extensions_lower = tuple(ext.lower() for ext in extensions)

    uri_class_pairs: list[tuple[str, str]] = []
    class_names: set[str] = set()

    for uri in iter_s3_prefix(split_prefix):
        if not uri.lower().endswith(extensions_lower):
            continue

        if not uri.startswith(split_prefix):
            continue

        relative_path = uri[len(split_prefix) :]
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
        class_name: index
        for index, class_name in enumerate(sorted_class_names)
    }

    samples = [
        Sample(
            sample_id=f"{dataset_id}:{split}:{index}",
            source_uri=uri,
            label=class_to_idx[class_name],
            class_name=class_name,
            transform_name=transform_name,
        )
        for index, (uri, class_name) in enumerate(uri_class_pairs)
    ]

    dataset = Dataset(
        dataset_id=dataset_id,
        samples=samples,
        batch_size=batch_size,
        payload_format=PayloadFormat.TORCH_BATCH,
        dataset_format="image_folder",
        drop_last=drop_last,
        shuffle=shuffle,
        seed=seed,
        transform_name=transform_name,
        metadata={
            "storage": "s3",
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
        try:
            _save_dataset_manifest_to_s3(
                dataset=dataset,
                manifest_uri=manifest_uri,
            )
        except Exception:
            LOGGER.exception("failed to save manifest to %s", manifest_uri)

    return dataset


def _default_manifest_uri(
    *,
    prefix_uri: str,
    dataset_id: str,
    split: str,
) -> str:
    base = prefix_uri.rstrip("/")
    return f"{base}/batchflow/manifests/{dataset_id}_{split}.manifest.json"


def _load_dataset_from_s3(
    *,
    manifest_uri: str,
    batch_size: int,
    transform_name: str | None,
    drop_last: bool,
    shuffle: bool,
    seed: int,
    default_payload_format: PayloadFormat,
    default_dataset_format: str,
) -> Dataset | None:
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
        return _dataset_from_payload(
            payload,
            batch_size=batch_size,
            transform_name=transform_name,
            drop_last=drop_last,
            shuffle=shuffle,
            seed=seed,
            default_payload_format=default_payload_format,
            default_dataset_format=default_dataset_format,
        )
    except Exception:
        LOGGER.exception("failed parsing manifest payload from %s", manifest_uri)
        return None


def _dataset_from_payload(
    payload: dict[str, Any],
    *,
    batch_size: int,
    transform_name: str | None,
    drop_last: bool,
    shuffle: bool,
    seed: int,
    default_payload_format: PayloadFormat,
    default_dataset_format: str,
) -> Dataset:
    metadata = dict(payload.get("metadata", {}))

    payload_format = _payload_format_from_payload(
        payload,
        default=default_payload_format,
    )
    dataset_format = str(payload.get("dataset_format") or default_dataset_format)

    samples = [
        Sample(
            sample_id=str(item["sample_id"]),
            source_uri=str(item["source_uri"]),
            label=int(item["label"]) if item.get("label") is not None else None,
            class_name=(
                str(item["class_name"])
                if item.get("class_name") is not None
                else None
            ),
            transform_name=transform_name,
        )
        for item in payload.get("samples", [])
    ]

    metadata["num_samples"] = len(samples)

    return Dataset(
        dataset_id=str(payload["dataset_id"]),
        samples=samples,
        batch_size=batch_size,
        payload_format=payload_format,
        dataset_format=dataset_format,
        drop_last=drop_last,
        shuffle=shuffle,
        seed=seed,
        transform_name=transform_name,
        metadata=metadata,
    )


def _save_dataset_manifest_to_s3(
    *,
    dataset: Dataset,
    manifest_uri: str,
) -> None:
    payload = {
        "dataset_id": dataset.dataset_id,
        "dataset_format": dataset.dataset_format,
        "payload_format": dataset.payload_format.value,
        "metadata": dict(dataset.metadata),
        "samples": [
            {
                "sample_id": sample.sample_id,
                "source_uri": sample.source_uri,
                "label": sample.label,
                "class_name": sample.class_name,
            }
            for sample in dataset.samples
        ],
    }

    write_s3_json(manifest_uri, payload)


def _payload_format_from_payload(
    payload: dict[str, Any],
    *,
    default: PayloadFormat,
) -> PayloadFormat:
    value = payload.get("payload_format")

    if not value:
        return default

    return PayloadFormat(str(value))