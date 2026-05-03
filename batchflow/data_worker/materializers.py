from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image

from batchflow.common.s3io import read_s3_bytes
from batchflow.common.transforms import build_image_transform
from batchflow.proto import batchflow_pb2


@dataclass(frozen=True)
class MaterializedPayload:
    payload: bytes
    payload_format: str


class BatchMaterializer:
    def __init__(
        self,
        *,
        s3_fetch_threads: int,
        decode_threads: int,
    ) -> None:
        self.s3_fetch_threads = s3_fetch_threads
        self.decode_threads = decode_threads
        self.s3_client = None

    def materialize(
        self,
        batch: batchflow_pb2.Batch,
    ) -> MaterializedPayload:
        if _is_s3_image_batch(batch):
            return MaterializedPayload(
                payload=self._materialize_image_batch_binary(batch),
                payload_format="torch_image_batch_v1",
            )

        if _is_memory_synthetic_batch(batch):
            return MaterializedPayload(
                payload=self._materialize_synthetic_json_batch(batch),
                payload_format="json_synthetic_batch_v1",
            )

        sample_uris = [sample.source_uri for sample in batch.samples[:3]]

        raise NotImplementedError(
            "unsupported batch type; expected S3 image batch or memory synthetic batch. "
            f"sample_uris={sample_uris}"
        )

    def _fetch_one_sample(
        self,
        sample: batchflow_pb2.Sample,
    ) -> tuple[batchflow_pb2.Sample, bytes, float]:
        io_start = time.perf_counter()
        raw = read_s3_bytes(sample.source_uri, s3_client=self.s3_client)
        worker_io_time_sec = time.perf_counter() - io_start

        return sample, raw, worker_io_time_sec

    def _decode_transform_one_sample(
        self,
        item: tuple[int, batchflow_pb2.Sample, bytes, float],
        *,
        transform,
    ) -> tuple[int, dict[str, Any]]:
        idx, sample, raw, worker_io_time_sec = item

        decode_start = time.perf_counter()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        worker_decode_time_sec = time.perf_counter() - decode_start

        transform_start = time.perf_counter()
        image_tensor = transform(image)
        worker_transform_time_sec = time.perf_counter() - transform_start

        return idx, {
            "image_tensor": image_tensor,
            "label": int(sample.label) if sample.has_label else -1,
            "sample_id": sample.sample_id,
            "class_name": sample.class_name,
            "source_uri": sample.source_uri,
            "worker_io_time_sec": worker_io_time_sec,
            "worker_decode_time_sec": worker_decode_time_sec,
            "worker_transform_time_sec": worker_transform_time_sec,
        }

    def _materialize_image_batch_binary(
        self,
        batch: batchflow_pb2.Batch,
    ) -> bytes:
        transform = build_image_transform(batch.transform_name or None)

        if self.s3_fetch_threads <= 1:
            fetched = [
                self._fetch_one_sample(sample)
                for sample in batch.samples
            ]
        else:
            with ThreadPoolExecutor(max_workers=self.s3_fetch_threads) as executor:
                fetched = list(
                    executor.map(self._fetch_one_sample, batch.samples)
                )

        indexed_fetched = [
            (idx, sample, raw, worker_io_time_sec)
            for idx, (sample, raw, worker_io_time_sec) in enumerate(fetched)
        ]

        if self.decode_threads <= 1:
            decoded_transformed = [
                self._decode_transform_one_sample(
                    item,
                    transform=transform,
                )
                for item in indexed_fetched
            ]
        else:
            with ThreadPoolExecutor(max_workers=self.decode_threads) as executor:
                decoded_transformed = list(
                    executor.map(
                        lambda item: self._decode_transform_one_sample(
                            item,
                            transform=transform,
                        ),
                        indexed_fetched,
                    )
                )

        decoded_transformed.sort(key=lambda item: item[0])

        images: list[torch.Tensor] = []
        labels: list[int] = []
        sample_ids: list[str] = []
        class_names: list[str] = []
        source_uris: list[str] = []
        worker_io_times: list[float] = []
        worker_decode_times: list[float] = []
        worker_transform_times: list[float] = []

        for _, result in decoded_transformed:
            images.append(result["image_tensor"])
            labels.append(result["label"])
            sample_ids.append(result["sample_id"])
            class_names.append(result["class_name"])
            source_uris.append(result["source_uri"])
            worker_io_times.append(result["worker_io_time_sec"])
            worker_decode_times.append(result["worker_decode_time_sec"])
            worker_transform_times.append(result["worker_transform_time_sec"])

        stack_start = time.perf_counter()
        image_batch = torch.stack(images, dim=0)
        label_batch = torch.tensor(labels, dtype=torch.long)
        worker_stack_time_sec = time.perf_counter() - stack_start

        batch_payload = {
            "image": image_batch,
            "label": label_batch,
            "sample_id": sample_ids,
            "class_name": class_names,
            "source_uri": source_uris,
            "worker_io_time_sec": torch.tensor(worker_io_times, dtype=torch.float32),
            "worker_decode_time_sec": torch.tensor(
                worker_decode_times,
                dtype=torch.float32,
            ),
            "worker_transform_time_sec": torch.tensor(
                worker_transform_times,
                dtype=torch.float32,
            ),
            "worker_stack_time_sec": float(worker_stack_time_sec),
            "worker_serialize_time_sec": 0.0,
            "batch_size": len(images),
            "batch_id": batch.batch_id,
            "dataset_id": batch.dataset_id,
            "batch_index": int(batch.batch_index),
            "epoch": int(batch.epoch),
            "transform_name": batch.transform_name,
        }

        serialize_start = time.perf_counter()
        buf = io.BytesIO()
        torch.save(batch_payload, buf)
        worker_serialize_time_sec = time.perf_counter() - serialize_start

        batch_payload["worker_serialize_time_sec"] = float(worker_serialize_time_sec)

        buf = io.BytesIO()
        torch.save(batch_payload, buf)

        return buf.getvalue()

    def _materialize_synthetic_json_batch(
        self,
        batch: batchflow_pb2.Batch,
    ) -> bytes:
        rows: list[dict[str, Any]] = []

        for sample in batch.samples:
            x = _synthetic_sample_index(sample.source_uri)

            rows.append(
                {
                    "sample_id": sample.sample_id,
                    "source_uri": sample.source_uri,
                    "x": x,
                    "x2": x * 2,
                    "label": x % 3,
                    "batch_id": batch.batch_id,
                    "dataset_id": batch.dataset_id,
                    "batch_index": int(batch.batch_index),
                    "epoch": int(batch.epoch),
                    "transform_name": batch.transform_name,
                }
            )

        return json.dumps(rows, separators=(",", ":")).encode("utf-8")


def _is_s3_image_batch(batch: batchflow_pb2.Batch) -> bool:
    return all(
        str(sample.source_uri).startswith("s3://")
        for sample in batch.samples
    )


def _is_memory_synthetic_batch(batch: batchflow_pb2.Batch) -> bool:
    return all(
        str(sample.source_uri).startswith("memory://synthetic")
        for sample in batch.samples
    )


def _synthetic_sample_index(source_uri: str) -> int:
    try:
        return int(source_uri.rsplit("/", 1)[-1].split("-")[-1])
    except ValueError as exc:
        raise ValueError(f"invalid synthetic sample URI: {source_uri}") from exc