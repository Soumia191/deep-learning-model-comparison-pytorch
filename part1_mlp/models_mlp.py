"""Modeles MLP pour la classification du cancer du sein.

Ce fichier contient deux implementations pedagogiques :
- un MLP construit avec nn.Sequential ;
- un MLP construit avec une classe personnalisee nn.Module.
"""

from __future__ import annotations

import torch
from torch import nn


def build_sequential_mlp(input_dim: int, hidden_dim: int = 32, dropout: float = 0.20) -> nn.Sequential:
    """Construit un MLP binaire simple avec nn.Sequential."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.ReLU(),
        nn.Linear(hidden_dim // 2, 1),
    )


class CustomMLP(nn.Module):
    """MLP equivalent, ecrit sous forme de classe personnalisee."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.20) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu1 = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.relu2 = nn.ReLU()
        self.output = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return self.output(x)


def initialize_weights(model: nn.Module, method: str) -> None:
    """Applique une initialisation aux couches lineaires du modele.

    Args:
        model: modele PyTorch.
        method: "gaussian", "constant" ou "xavier".
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            if method == "gaussian":
                nn.init.normal_(module.weight, mean=0.0, std=0.05)
                nn.init.zeros_(module.bias)
            elif method == "constant":
                nn.init.constant_(module.weight, 0.01)
                nn.init.zeros_(module.bias)
            elif method == "xavier":
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            else:
                raise ValueError(f"Initialisation inconnue : {method}")
