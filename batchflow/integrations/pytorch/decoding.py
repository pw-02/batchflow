from __future__ import annotations

import io
import json
from typing import Any

import torch


def decode_payload(
    payload: bytes,
    *,
    payload_format: str,
) -> dict[str, Any]:
    if payload_format == "torch_image_batch_v1":
        buffer = io.BytesIO(payload)
        decoded = torch.load(buffer, map_location="cpu")

        if not isinstance(decoded, dict):
            raise TypeError(
                f"expected torch payload to decode to dict, "
                f"got {type(decoded).__name__}"
            )

        return decoded

    if payload_format in {
        "json_rows_v1",
        "json_synthetic_batch_v1",
        "existing_payload",
    }:
        rows = json.loads(payload.decode("utf-8"))

        if not isinstance(rows, list):
            raise TypeError(
                f"expected JSON payload to decode to list, "
                f"got {type(rows).__name__}"
            )

        return tensorize_rows(rows)

    raise ValueError(f"unknown payload_format={payload_format}")


def tensorize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "batch_size": 0,
            "sample_id": [],
        }

    first = rows[0]

    if "image" in first:
        images = torch.tensor(
            [row["image"] for row in rows],
            dtype=torch.float32,
        ) / 255.0

        if images.ndim == 4:
            images = images.permute(0, 3, 1, 2).contiguous()

        labels = torch.tensor(
            [int(row.get("label", 0)) for row in rows],
            dtype=torch.long,
        )

        return {
            "image": images,
            "label": labels,
            "sample_id": [str(row.get("sample_id", "")) for row in rows],
            "class_name": [str(row.get("class_name", "")) for row in rows],
            "source_uri": [str(row.get("source_uri", "")) for row in rows],
            "batch_size": int(images.shape[0]),
        }

    if "x" in first:
        x = torch.tensor(
            [int(row.get("x", 0)) for row in rows],
            dtype=torch.long,
        )

        output: dict[str, Any] = {
            "x": x,
            "sample_id": [str(row.get("sample_id", "")) for row in rows],
            "batch_size": int(x.shape[0]),
        }

        if "x2" in first:
            output["x2"] = torch.tensor(
                [int(row.get("x2", 0)) for row in rows],
                dtype=torch.long,
            )

        if "label" in first:
            output["label"] = torch.tensor(
                [int(row.get("label", 0)) for row in rows],
                dtype=torch.long,
            )

        return output

    return {
        "rows": rows,
        "sample_id": [str(row.get("sample_id", "")) for row in rows],
        "batch_size": len(rows),
    }


def pin_memory_batch(obj: Any) -> Any:
    if not torch.cuda.is_available():
        return obj

    if torch.is_tensor(obj):
        return obj.pin_memory()

    if isinstance(obj, dict):
        return {
            key: pin_memory_batch(value)
            for key, value in obj.items()
        }

    if isinstance(obj, list):
        return [pin_memory_batch(value) for value in obj]

    if isinstance(obj, tuple):
        return tuple(pin_memory_batch(value) for value in obj)

    return obj