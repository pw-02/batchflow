from __future__ import annotations

import time
from typing import Callable

import torch
from PIL import Image
from torchvision import transforms


# ---------------------------------------------------------------------
# Delay (for experiments)
# ---------------------------------------------------------------------

class DelayTransform:
    def __init__(self, delay_ms: float) -> None:
        self.delay_seconds = max(0.0, delay_ms / 1000.0)

    def __call__(self, x):
        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)
        return x


# ---------------------------------------------------------------------
# Transform builders
# ---------------------------------------------------------------------

def build_image_transform(
    name: str,
    *,
    delay_ms: float = 0.0,
) -> Callable[[Image.Image], torch.Tensor]:
    """
    Build a torchvision-based transform pipeline.

    Returns:
        Callable that maps PIL.Image -> torch.Tensor [C, H, W]
    """

    delay = DelayTransform(delay_ms)

    # -----------------------------------------------------------------
    # SIMPLE BASELINES
    # -----------------------------------------------------------------

    if name == "resize_224":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),  # float32 [0,1]
            delay,
        ])

    elif name == "resize_224_uint8":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.PILToTensor(),  # uint8 [C,H,W]
            delay,
        ])

    elif name == "center_crop_224":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            delay,
        ])

    elif name == "center_crop_224_uint8":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.PILToTensor(),
            delay,
        ])

    # -----------------------------------------------------------------
    # IMAGENET STYLE
    # -----------------------------------------------------------------

    elif name == "imagenet_train":
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            delay,
        ])

    elif name == "imagenet_train_uint8":
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
            delay,
        ])

    elif name == "imagenet_eval":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            delay,
        ])
    # -----------------------------------------------------------------
    # CIFAR10 STYLE
    # -----------------------------------------------------------------

    elif name == "cifar10_train":
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            delay,
        ])

    elif name == "cifar10_eval":
        return transforms.Compose([
            transforms.ToTensor(),
            delay,
        ])

    elif name == "cifar10_train_uint8":
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
            delay,
        ])
    # -----------------------------------------------------------------
    # LIGHT AUGMENTATION
    # -----------------------------------------------------------------

    elif name == "light_aug":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            delay,
        ])

    elif name == "light_aug_uint8":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.PILToTensor(),
            delay,
        ])

    # -----------------------------------------------------------------
    # HEAVY AUGMENTATION (FLOAT ONLY)
    # -----------------------------------------------------------------

    elif name == "heavy_aug":
        return transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.4,
                hue=0.1,
            ),
            transforms.ToTensor(),
            delay,
        ])

    # -----------------------------------------------------------------
    # BLUR / DISTORTION (EXPENSIVE)
    # -----------------------------------------------------------------

    elif name == "blur_aug":
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.GaussianBlur(kernel_size=5),
            transforms.ToTensor(),
            delay,
        ])

    # -----------------------------------------------------------------
    # DEBUG / NOOP
    # -----------------------------------------------------------------

    elif name == "none":
        return transforms.Compose([
            transforms.ToTensor(),
            delay,
        ])

    elif name == "identity_uint8":
        return transforms.Compose([
            transforms.PILToTensor(),
            delay,
        ])

    else:
        raise ValueError(f"unknown transform name: {name}")