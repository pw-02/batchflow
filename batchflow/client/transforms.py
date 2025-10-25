# batchflow/client/transforms.py
import torchvision.transforms as T


def build_torch_transform_from_json(config: dict):
    """
    Build a torchvision.transforms.Compose pipeline from a JSON-like config.

    Example config:
    {
        "resize": 256,
        "augmentations": [
            {"RandomCrop": {"size": 224}},
            "RandomHorizontalFlip",
            {"ColorJitter": {"brightness": 0.2, "contrast": 0.2}}
        ],
        "normalize": {"mean": [0.485, 0.456, 0.406],
                      "std": [0.229, 0.224, 0.225]}
    }
    """

    REGISTRY = {
        "Resize": T.Resize,
        "RandomCrop": T.RandomCrop,
        "ColorJitter": T.ColorJitter,
        "RandomHorizontalFlip": T.RandomHorizontalFlip,
        "RandomVerticalFlip": T.RandomVerticalFlip,
        "CenterCrop": T.CenterCrop,
        "Grayscale": T.Grayscale,
    }

    transforms_list = []

    # Resize first (if given)
    if "resize" in config:
        transforms_list.append(T.Resize(config["resize"]))

    # Augmentations list
    for aug in config.get("augmentations", []):
        if isinstance(aug, str):
            aug_name, aug_args = aug, {}
        elif isinstance(aug, dict):
            if len(aug) != 1:
                raise ValueError(f"Augmentation dict must have a single key: {aug}")
            aug_name, aug_args = next(iter(aug.items()))
        else:
            raise ValueError(f"Unsupported augmentation format: {aug}")

        if aug_name not in REGISTRY:
            raise ValueError(f"Unsupported augmentation: {aug_name}")

        transforms_list.append(REGISTRY[aug_name](**aug_args))

    # Always convert to tensor
    transforms_list.append(T.ToTensor())

    # Optional normalization
    if "normalize" in config:
        norm = config["normalize"]
        mean = norm.get("mean", [0.0, 0.0, 0.0])
        std = norm.get("std", [1.0, 1.0, 1.0])
        transforms_list.append(T.Normalize(mean=mean, std=std))

    return T.Compose(transforms_list)
