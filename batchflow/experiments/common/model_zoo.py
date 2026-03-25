from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class TinyImageModel(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _replace_classifier(module: nn.Module, num_classes: int) -> nn.Module:
    if hasattr(module, "fc") and isinstance(module.fc, nn.Linear):
        in_features = module.fc.in_features
        module.fc = nn.Linear(in_features, num_classes)
        return module

    if hasattr(module, "classifier"):
        classifier = module.classifier

        if isinstance(classifier, nn.Linear):
            in_features = classifier.in_features
            module.classifier = nn.Linear(in_features, num_classes)
            return module

        if isinstance(classifier, nn.Sequential):
            layers = list(classifier)
            for idx in range(len(layers) - 1, -1, -1):
                if isinstance(layers[idx], nn.Linear):
                    in_features = layers[idx].in_features
                    layers[idx] = nn.Linear(in_features, num_classes)
                    module.classifier = nn.Sequential(*layers)
                    return module

    raise ValueError(
        f"do not know how to replace classifier for model type {type(module).__name__}"
    )


def build_model(
    model_name: str,
    *,
    num_classes: int,
    pretrained: bool = False,
) -> nn.Module:
    """
    Build a model by name.

    Supported:
    - tiny
    - resnet18
    - resnet50
    - mobilenet_v3_small
    - mobilenet_v3_large
    - vgg16
    - efficientnet_b0
    """
    weights = None
    if pretrained:
        # Keep simple for now; can add explicit weights enums later if needed.
        weights = "DEFAULT"

    if model_name == "tiny":
        return TinyImageModel(num_classes=num_classes)

    if model_name == "resnet18":
        model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT if pretrained else None
        )
        return _replace_classifier(model, num_classes)

    if model_name == "resnet50":
        model = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT if pretrained else None
        )
        return _replace_classifier(model, num_classes)

    if model_name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
        return _replace_classifier(model, num_classes)

    if model_name == "mobilenet_v3_large":
        model = models.mobilenet_v3_large(
            weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        )
        return _replace_classifier(model, num_classes)

    if model_name == "vgg16":
        model = models.vgg16(
            weights=models.VGG16_Weights.DEFAULT if pretrained else None
        )
        return _replace_classifier(model, num_classes)

    if model_name == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        return _replace_classifier(model, num_classes)

    raise ValueError(f"unknown model_name={model_name}")


def prepare_model_images(images: torch.Tensor) -> torch.Tensor:
    """
    Ensure model input is float32 in [0,1] if source is uint8.
    """
    if images.dtype == torch.uint8:
        return images.float().div_(255.0)
    return images.float()