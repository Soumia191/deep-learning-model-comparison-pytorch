"""Modeles MLP et CNN pour Fashion-MNIST."""

from __future__ import annotations

import torch
from torch import nn


class ImageMLP(nn.Module):
    """MLP simple applique a une image aplatie 28 x 28."""

    def __init__(self, hidden_dim: int = 256, num_classes: int = 10) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class LeNetCNN(nn.Module):
    """CNN inspire de LeNet, adapte a Fashion-MNIST."""

    def __init__(
        self,
        padding: int = 1,
        stride: int = 1,
        pooling: str = "max",
        filters: tuple[int, int] = (16, 32),
        use_1x1: bool = False,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if pooling == "max":
            pool_layer = nn.MaxPool2d
        elif pooling == "avg":
            pool_layer = nn.AvgPool2d
        else:
            raise ValueError("pooling doit etre 'max' ou 'avg'.")

        first_filters, second_filters = filters
        layers: list[nn.Module] = [
            nn.Conv2d(1, first_filters, kernel_size=3, stride=stride, padding=padding),
            nn.ReLU(),
            pool_layer(kernel_size=2, stride=2),
            nn.Conv2d(first_filters, second_filters, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        ]
        if use_1x1:
            layers.extend(
                [
                    nn.Conv2d(second_filters, second_filters, kernel_size=1),
                    nn.ReLU(),
                ]
            )
        layers.append(pool_layer(kernel_size=2, stride=2))
        self.features = nn.Sequential(*layers)
        feature_dim = self._infer_feature_dim()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, num_classes),
        )

    def _infer_feature_dim(self) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            return int(self.features(dummy).numel())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class ImprovedCNN(nn.Module):
    """Variante CNN plus robuste avec BatchNorm, dropout et convolution 1x1."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)
