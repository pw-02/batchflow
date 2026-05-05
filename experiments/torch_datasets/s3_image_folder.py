from __future__ import annotations

import time
from dataclasses import dataclass
from io import BytesIO
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset as TorchDataset

from batchflow.common.core import Dataset as BatchFlowDataset
from batchflow.common.s3io import read_s3_bytes
from batchflow.common.transforms import build_image_transform
from batchflow.coordinator.dataset_builder import build_s3_imagefolder_dataset


@dataclass(frozen=True)
class S3ImageSample:
    uri: str
    class_name: str
    label: int
    split: str


def samples_from_batchflow_dataset(
    dataset: BatchFlowDataset,
    *,
    split: str,
) -> tuple[list[S3ImageSample], dict[str, int]]:
    samples: list[S3ImageSample] = []
    class_to_idx: dict[str, int] = {}

    for sample in dataset.samples:
        class_name = str(sample.metadata.get("class_name", ""))
        label = int(sample.metadata.get("label", 0))

        class_to_idx.setdefault(class_name, label)

        samples.append(
            S3ImageSample(
                uri=sample.source_uri,
                class_name=class_name,
                label=label,
                split=split,
            )
        )

    class_to_idx = dict(sorted(class_to_idx.items(), key=lambda item: item[1]))
    return samples, class_to_idx


class S3ImageFolderDataset(TorchDataset):
    def __init__(
        self,
        *,
        dataset_id: str,
        prefix_uri: str,
        split: str = "train",
        transform_name: str = "resize_224",
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        manifest_uri: str | None = None,
        use_cached_manifest: bool = True,
        write_manifest_if_missing: bool = True,
        force_rebuild_manifest: bool = False,
    ) -> None:
        self.dataset_id = dataset_id
        self.prefix_uri = prefix_uri
        self.split = split
        self.transform_name = transform_name

        dataset = build_s3_imagefolder_dataset(
            dataset_id=dataset_id,
            prefix_uri=prefix_uri,
            split=split,
            manifest_uri=manifest_uri,
            use_cached_manifest=use_cached_manifest,
            write_manifest_if_missing=write_manifest_if_missing,
            force_rebuild=force_rebuild_manifest,
        )

        self.samples, self.class_to_idx = samples_from_batchflow_dataset(
            dataset,
            split=split,
        )
        self.transform = transform or build_image_transform(transform_name)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]

        io_start = time.perf_counter()
        raw = read_s3_bytes(sample.uri)
        io_time_sec = time.perf_counter() - io_start

        decode_start = time.perf_counter()
        image = Image.open(BytesIO(raw)).convert("RGB")
        decode_time_sec = time.perf_counter() - decode_start

        transform_start = time.perf_counter()
        image_tensor = self.transform(image)
        transform_time_sec = time.perf_counter() - transform_start

        return {
            "image": image_tensor,
            "label": sample.label,
            "source_uri": sample.uri,
            "class_name": sample.class_name,
            "io_time_sec": torch.tensor(io_time_sec, dtype=torch.float32),
            "decode_time_sec": torch.tensor(decode_time_sec, dtype=torch.float32),
            "transform_time_sec": torch.tensor(transform_time_sec, dtype=torch.float32),
        }