"""Model zoo: five binary classifiers with a single spoof logit."""

from __future__ import annotations

from torch import Tensor, nn
from torchvision import models

from .config import ARCHITECTURES


class CustomCNN(nn.Module):
    """Small CNN trained from scratch (about 0.32 M parameters).

    Four blocks of 3x3 convolution, batch normalisation, ReLU and 2x2 max
    pooling, followed by global average pooling, dropout and a linear layer.
    """

    def __init__(self, channels: tuple[int, ...] = (32, 64, 128, 192), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            layers += [
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_channels = out_channels
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(in_channels, 1)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.classifier(self.features(x)).flatten()


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Create an architecture whose output is one logit per image.

    ``custom_cnn`` is always randomly initialised; the other models load
    ImageNet weights when ``pretrained`` is true.
    """
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}; choose from {ARCHITECTURES}")
    if name == "custom_cnn":
        return CustomCNN()
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    elif name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    else:  # deit_tiny
        import timm

        model = timm.create_model("deit_tiny_patch16_224", pretrained=pretrained, num_classes=1)
    return model


def count_parameters(model: nn.Module) -> int:
    """Total number of parameters (trainable and frozen)."""
    return sum(p.numel() for p in model.parameters())
