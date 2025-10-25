# batchflow/client/transforms.py
import torchvision.transforms as T

def build_transform_from_config(config: dict):
    """Builds a torchvision transform pipeline from a dict config."""
    transforms = []

    # Resize
    if "resize" in config:
        size = config["resize"]
        transforms.append(T.Resize(size))

    # Augmentations
    for aug in config.get("augmentations", []):
        if aug == "RandomHorizontalFlip":
            transforms.append(T.RandomHorizontalFlip())
        elif aug == "RandomCrop":
            transforms.append(T.RandomCrop(config.get("crop_size", 32), padding=4))

    # Convert to tensor
    transforms.append(T.ToTensor())

    # Normalize
    if "normalize" in config:
        norm = config["normalize"]
        transforms.append(T.Normalize(mean=norm["mean"], std=norm["std"]))

    return T.Compose(transforms)
