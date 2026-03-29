from __future__ import annotations

MODEL_NAMES: tuple[str, ...] = (
    "resnet18",
    "resnet50",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "vgg16",
)

MODEL_TRANSFORM_MAP: dict[str, str] = {
    "resnet18": "imagenet_train",
    "resnet50": "imagenet_train",
    "mobilenet_v3_small": "imagenet_train",
    "mobilenet_v3_large": "imagenet_train",
    "vgg16": "imagenet_train",
}

PYTORCH_WORKER_SWEEP: tuple[tuple[int, bool], ...] = (
    (0, False),
    (2, False),
    (2, True),
    (4, False),
    (4, True),
    (8, False),
    (8, True),
)

BATCHFLOW_WORKER_SWEEP: tuple[int, ...] = (
    1,
    2,
    4,
    8,
)