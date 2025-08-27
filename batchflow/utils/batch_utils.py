# batchflow/utils/batch_utils.py
import os
import torch
import lz4.frame
import torchvision.transforms as T
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Dict


def serialize(inputs: torch.Tensor, labels: torch.Tensor, use_compression: bool = True) -> bytes:
    """Serialize and (optionally) compress a batch."""
    with BytesIO() as buffer:
        torch.save((inputs, labels), buffer)
        data = buffer.getvalue()
    return lz4.frame.compress(data) if use_compression else data


def deserialize(data: bytes, use_compression: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decompress and deserialize a batch."""
    raw = lz4.frame.decompress(data) if use_compression else data
    with BytesIO(raw) as buffer:
        return torch.load(buffer)


def build_transforms_from_dict(config: Dict) -> T.Compose:
    """Construct torchvision transforms from a config dictionary."""
    transforms_list = []

    if not config:
        return T.Compose([T.ToTensor()])

    # resize
    if "resize" in config:
        transforms_list.append(T.Resize(config["resize"]))

    # augmentations
    for aug in config.get("augmentations", []):
        if isinstance(aug, str):  # e.g. "RandomHorizontalFlip"
            aug_name, aug_args = aug, {}
        elif isinstance(aug, dict):  # e.g. {"ColorJitter": {...}}
            aug_name, aug_args = next(iter(aug.items()))
        else:
            raise ValueError(f"Unsupported augmentation format: {aug}")

        if not hasattr(T, aug_name):
            raise ValueError(f"Unsupported augmentation: {aug_name}")
        transforms_list.append(getattr(T, aug_name)(**aug_args))

    # always ToTensor before Normalize
    transforms_list.append(T.ToTensor())

    # normalize
    if "normalize" in config:
        norm = config["normalize"]
        transforms_list.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

    return T.Compose(transforms_list)


def apply_transforms_parallel(samples: List[Tuple], transform: T.Compose, max_workers: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply transforms to a batch of samples in parallel."""
    with ThreadPoolExecutor(max_workers=max_workers or (os.cpu_count() or 4)) as ex:
        results = list(ex.map(lambda pair: (transform(pair[0]), pair[1]), samples))
    inputs, labels = zip(*results)
    return torch.stack(inputs), torch.tensor(labels, dtype=torch.long)
