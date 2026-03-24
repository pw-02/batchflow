from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
from PIL import Image


class Compose:
    def __init__(self, transforms: list[Callable[[Any], Any]]) -> None:
        self.transforms = transforms

    def __call__(self, x: Any) -> Any:
        for transform in self.transforms:
            x = transform(x)
        return x


class EnsureRGB:
    def __call__(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB")


class ResizeImage:
    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return image.resize(self.size)


class ToTensorCHW:
    def __call__(self, image: Image.Image) -> torch.Tensor:
        data = torch.tensor(list(image.getdata()), dtype=torch.float32) / 255.0
        h, w = image.size[1], image.size[0]
        return data.view(h, w, 3).permute(2, 0, 1).contiguous()


class Delay:
    """
    Simulates extra per-sample preprocessing time.
    Works on any input type and returns it unchanged.
    """

    def __init__(self, delay_ms: float) -> None:
        self.delay_seconds = max(0.0, delay_ms / 1000.0)

    def __call__(self, x: Any) -> Any:
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        return x


@dataclass(frozen=True)
class TransformConfig:
    transform_name: str = "resize_224"
    delay_ms: float = 0.0


def build_image_transform(
    transform_name: str,
    *,
    delay_ms: float = 0.0,
) -> Callable[[Image.Image], torch.Tensor]:
    if transform_name == "resize_224":
        return Compose(
            [
                EnsureRGB(),
                ResizeImage((224, 224)),
                ToTensorCHW(),
                Delay(delay_ms),
            ]
        )

    if transform_name == "resize_32":
        return Compose(
            [
                EnsureRGB(),
                ResizeImage((32, 32)),
                ToTensorCHW(),
                Delay(delay_ms),
            ]
        )

    if transform_name == "identity_tensor":
        return Compose(
            [
                EnsureRGB(),
                ToTensorCHW(),
                Delay(delay_ms),
            ]
        )

    raise ValueError(f"unknown transform pipeline: {transform_name}")


def apply_image_transform_to_hwc_uint8_list(
    image: Image.Image,
    *,
    transform_name: str,
    delay_ms: float = 0.0,
) -> list[list[list[int]]]:
    """
    Apply a named transform pipeline and convert the resulting tensor into
    a JSON-serializable HWC uint8 nested list for worker payloads.
    """
    tensor = build_image_transform(transform_name, delay_ms=delay_ms)(image)

    if tensor.ndim != 3 or tensor.shape[0] != 3:
        raise ValueError(
            f"expected transformed image tensor with shape [3, H, W], got {tuple(tensor.shape)}"
        )

    hwc = (
        tensor.permute(1, 2, 0)
        .mul(255.0)
        .clamp(0, 255)
        .to(torch.uint8)
        .cpu()
        .tolist()
    )
    return hwc