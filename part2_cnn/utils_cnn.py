"""Fonctions utilitaires pour la Partie 2 CNN."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from manual_ops import average_pool2d, cross_correlation_2d, max_pool2d


CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_dataloaders(
    data_dir: Path,
    batch_size: int = 128,
    seed: int = 42,
    quick: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, int]]:
    """Charge Fashion-MNIST, normalise les images et cree train/val/test loaders."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    train_val_dataset = datasets.FashionMNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.FashionMNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform,
    )

    if quick:
        train_val_dataset = _balanced_subset(train_val_dataset, samples_per_class=300)
        test_dataset = _balanced_subset(test_dataset, samples_per_class=100)

    val_size = int(0.10 * len(train_val_dataset))
    train_size = len(train_val_dataset) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(train_val_dataset, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    split_info = {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset),
        "random_state": seed,
        "normalized": True,
    }
    return train_loader, val_loader, test_loader, split_info


def _balanced_subset(dataset: datasets.FashionMNIST, samples_per_class: int) -> Subset:
    targets = np.array(dataset.targets)
    indices: list[int] = []
    for class_id in range(10):
        class_indices = np.where(targets == class_id)[0][:samples_per_class]
        indices.extend(class_indices.tolist())
    return Subset(dataset, indices)


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float = 1e-3,
) -> Dict[str, List[float]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    model.to(device)

    for _ in range(epochs):
        model.train()
        train_losses = []
        train_accuracies = []
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())
            train_accuracies.append(_accuracy_from_logits(logits.detach(), targets))

        val_loss, val_acc = evaluate_loss_accuracy(model, val_loader, criterion, device)
        history["train_loss"].append(float(np.mean(train_losses)))
        history["train_acc"].append(float(np.mean(train_accuracies)))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

    return history


def evaluate_loss_accuracy(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    losses = []
    accuracies = []
    with torch.no_grad():
        for images, targets in data_loader:
            images, targets = images.to(device), targets.to(device)
            logits = model(images)
            losses.append(criterion(logits, targets).item())
            accuracies.append(_accuracy_from_logits(logits, targets))
    return float(np.mean(losses)), float(np.mean(accuracies))


def _accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = torch.argmax(logits, dim=1)
    return (predictions == targets).float().mean().item()


def collect_predictions(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for images, targets in data_loader:
            logits = model(images.to(device))
            predictions = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred.extend(predictions.tolist())
            y_true.extend(targets.numpy().tolist())
    return np.array(y_true), np.array(y_pred)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def save_comparison_table(rows: Iterable[Dict[str, object]], output_path: Path) -> pd.DataFrame:
    dataframe = pd.DataFrame(rows)
    dataframe = dataframe.sort_values(by=["f1_score", "accuracy"], ascending=False)
    dataframe.to_csv(output_path, index=False)
    return dataframe


def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)
    output_path.write_text(report, encoding="utf-8")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, title: str) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(9, 8))
    display.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45, colorbar=False)
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_history(history: Dict[str, List[float]], output_path: Path, title: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(11, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="train")
    plt.plot(epochs, history["val_loss"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss - {title}")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="train")
    plt.plot(epochs, history["val_acc"], label="validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Accuracy - {title}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_feature_maps(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    output_path: Path,
) -> None:
    """Sauvegarde quelques cartes d'activation de la premiere couche CNN."""
    if not hasattr(model, "features"):
        return
    model.eval()
    images, _ = next(iter(data_loader))
    image = images[:1].to(device)
    first_conv = next((module for module in model.features if isinstance(module, nn.Conv2d)), None)
    if first_conv is None:
        return
    with torch.no_grad():
        maps = first_conv(image).cpu()[0]

    n_maps = min(8, maps.shape[0])
    plt.figure(figsize=(10, 3))
    for index in range(n_maps):
        plt.subplot(1, n_maps, index + 1)
        plt.imshow(maps[index], cmap="viridis")
        plt.axis("off")
        plt.title(f"F{index + 1}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def verify_manual_operations(output_path: Path) -> Dict[str, object]:
    """Compare les operations manuelles avec PyTorch et sauvegarde les ecarts."""
    image = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ]
    )
    kernel = torch.tensor([[1.0, 0.0], [-1.0, 2.0]])

    manual_corr = cross_correlation_2d(image, kernel, padding=1, stride=1)
    torch_corr = F.conv2d(image.view(1, 1, 4, 4), kernel.view(1, 1, 2, 2), padding=1).view_as(manual_corr)
    manual_max = max_pool2d(image, kernel_size=2, stride=2)
    torch_max = F.max_pool2d(image.view(1, 1, 4, 4), kernel_size=2, stride=2).view_as(manual_max)
    manual_avg = average_pool2d(image, kernel_size=2, stride=2)
    torch_avg = F.avg_pool2d(image.view(1, 1, 4, 4), kernel_size=2, stride=2).view_as(manual_avg)

    result = {
        "cross_correlation_matches_pytorch": bool(torch.allclose(manual_corr, torch_corr)),
        "max_pooling_matches_pytorch": bool(torch.allclose(manual_max, torch_max)),
        "average_pooling_matches_pytorch": bool(torch.allclose(manual_avg, torch_avg)),
        "max_abs_error_correlation": float(torch.max(torch.abs(manual_corr - torch_corr)).item()),
        "max_abs_error_max_pooling": float(torch.max(torch.abs(manual_max - torch_max)).item()),
        "max_abs_error_average_pooling": float(torch.max(torch.abs(manual_avg - torch_avg)).item()),
        "conv_28_kernel3_padding0_stride1": 26,
        "conv_28_kernel3_padding1_stride1": 28,
        "conv_28_kernel3_padding1_stride2": 14,
        "pool_28_kernel2_stride2": 14,
    }
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
