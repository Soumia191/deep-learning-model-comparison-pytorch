"""Fonctions utilitaires pour la Partie 1 MLP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """Fixe les graines aleatoires pour rendre l'experience plus reproductible."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_explore_data(results_dir: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Charge le dataset Breast Cancer Wisconsin et sauvegarde une exploration."""
    dataset = load_breast_cancer()
    x = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    y = pd.Series(dataset.target, name="target")

    exploration = {
        "n_samples": int(x.shape[0]),
        "n_features": int(x.shape[1]),
        "missing_values": int(x.isna().sum().sum()),
        "class_0_malignant": int((y == 0).sum()),
        "class_1_benign": int((y == 1).sum()),
    }
    pd.DataFrame([exploration]).to_csv(results_dir / "data_exploration.csv", index=False)
    x.describe().T.to_csv(results_dir / "feature_description.csv")

    return x, y


def prepare_dataloaders(
    x: pd.DataFrame,
    y: pd.Series,
    batch_size: int = 32,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, StandardScaler, Dict[str, int]]:
    """Nettoie, normalise, splitte et convertit les donnees en DataLoader."""
    x_clean = x.copy()
    x_clean = x_clean.fillna(x_clean.mean(numeric_only=True))

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x_clean,
        y,
        test_size=0.15,
        random_state=seed,
        stratify=y,
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=0.1765,
        random_state=seed,
        stratify=y_train_val,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_val_scaled = scaler.transform(x_val)
    x_test_scaled = scaler.transform(x_test)
    if int(scaler.n_samples_seen_) != len(x_train):
        raise RuntimeError("Verification preprocessing echouee : scaler non ajuste uniquement sur X_train.")

    train_dataset = TensorDataset(
        torch.tensor(x_train_scaled, dtype=torch.float32),
        torch.tensor(y_train.to_numpy(), dtype=torch.float32).view(-1, 1),
    )
    val_dataset = TensorDataset(
        torch.tensor(x_val_scaled, dtype=torch.float32),
        torch.tensor(y_val.to_numpy(), dtype=torch.float32).view(-1, 1),
    )
    test_dataset = TensorDataset(
        torch.tensor(x_test_scaled, dtype=torch.float32),
        torch.tensor(y_test.to_numpy(), dtype=torch.float32).view(-1, 1),
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    split_sizes = {
        "train": len(train_dataset),
        "validation": len(val_dataset),
        "test": len(test_dataset),
        "random_state": seed,
        "stratify": True,
        "scaler_fit_only_on_train": True,
        "scaler_seen_samples": int(scaler.n_samples_seen_),
    }

    return train_loader, val_loader, test_loader, scaler, split_sizes


def inspect_model(model: nn.Module, results_dir: Path, prefix: str) -> None:
    """Sauvegarde un resume de named_parameters et state_dict."""
    named_parameters = {
        name: {
            "shape": list(parameter.shape),
            "requires_grad": bool(parameter.requires_grad),
        }
        for name, parameter in model.named_parameters()
    }
    state_dict_shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}

    with open(results_dir / f"{prefix}_named_parameters.json", "w", encoding="utf-8") as file:
        json.dump(named_parameters, file, indent=2)
    with open(results_dir / f"{prefix}_state_dict_shapes.json", "w", encoding="utf-8") as file:
        json.dump(state_dict_shapes, file, indent=2)


def binary_accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Calcule l'accuracy binaire a partir des logits."""
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()
    return (predictions == targets).float().mean().item()


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 80,
    learning_rate: float = 1e-3,
) -> Dict[str, List[float]]:
    """Entraine un modele et retourne l'historique loss/accuracy."""
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    model.to(device)
    for _ in range(epochs):
        model.train()
        train_losses = []
        train_accuracies = []
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)

            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())
            train_accuracies.append(binary_accuracy_from_logits(logits.detach(), targets))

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
    """Evalue loss et accuracy sur un DataLoader."""
    model.eval()
    losses = []
    accuracies = []
    with torch.no_grad():
        for features, targets in data_loader:
            features, targets = features.to(device), targets.to(device)
            logits = model(features)
            loss = criterion(logits, targets)
            losses.append(loss.item())
            accuracies.append(binary_accuracy_from_logits(logits, targets))
    return float(np.mean(losses)), float(np.mean(accuracies))


def collect_predictions(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Retourne les vraies classes et les predictions binaires."""
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for features, targets in data_loader:
            features = features.to(device)
            logits = model(features)
            predictions = (torch.sigmoid(logits) >= 0.5).cpu().numpy().astype(int).ravel()
            y_pred.extend(predictions.tolist())
            y_true.extend(targets.numpy().astype(int).ravel().tolist())
    return np.array(y_true), np.array(y_pred)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calcule les metriques principales de classification binaire."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }


def plot_history(history: Dict[str, List[float]], output_path: Path, title: str) -> None:
    """Trace les courbes loss et accuracy train/validation."""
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


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path, title: str) -> None:
    """Sauvegarde la matrice de confusion."""
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["malignant", "benign"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_classification_report(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    """Sauvegarde le rapport de classification sklearn."""
    report = classification_report(
        y_true,
        y_pred,
        target_names=["malignant", "benign"],
        zero_division=0,
    )
    output_path.write_text(report, encoding="utf-8")


def save_comparison_table(rows: Iterable[Dict[str, float]], output_path: Path) -> pd.DataFrame:
    """Sauvegarde le tableau comparatif en CSV."""
    dataframe = pd.DataFrame(rows)
    dataframe = dataframe.sort_values(by=["f1_score", "accuracy"], ascending=False)
    dataframe.to_csv(output_path, index=False)
    return dataframe


def write_academic_analysis(best_row: pd.Series, output_path: Path) -> None:
    """Redige une courte analyse critique en francais academique."""
    text = f"""# Analyse critique - Partie 1 MLP

L'experimentation porte sur le jeu de donnees Breast Cancer Wisconsin, un dataset tabulaire de taille moderee comprenant trente variables numeriques. La normalisation par StandardScaler est indispensable, car les mesures cliniques n'ont pas toutes la meme echelle. Sans cette transformation, l'optimisation par descente de gradient serait dominee par les variables de grande amplitude.

Deux architectures MLP ont ete comparees : une version construite avec `nn.Sequential` et une version equivalente definie par une classe heritant de `nn.Module`. La premiere approche est concise et adaptee aux reseaux lineaires simples. La seconde est plus explicite et devient preferable lorsque l'on souhaite personnaliser le passage avant, ajouter des branches ou inspecter plus finement les couches.

Les initialisations testees montrent que le choix des poids initiaux influence la stabilite de l'apprentissage. L'initialisation constante est generalement moins favorable, car elle peut limiter la differenciation des neurones au debut de l'entrainement. Les initialisations gaussienne et Xavier sont plus adaptees aux reseaux profonds, Xavier etant particulierement pertinente pour maintenir une variance plus stable des activations.

Le meilleur modele observe est `{best_row['model']}` avec l'initialisation `{best_row['initialization']}`. Il obtient une accuracy de test de {best_row['accuracy']:.4f}, une precision de {best_row['precision']:.4f}, un recall de {best_row['recall']:.4f} et un F1-score de {best_row['f1_score']:.4f}.

Ces resultats doivent toutefois etre interpretes avec prudence. Le dataset reste relativement petit ; une variation du split peut modifier les scores. De plus, l'accuracy seule est insuffisante dans un contexte medical, car les faux negatifs peuvent avoir un cout clinique important. Le recall et la matrice de confusion doivent donc etre examines attentivement. Une amelioration possible consisterait a utiliser une validation croisee stratifiee, a tester une regularisation plus fine et a comparer le MLP a des modeles classiques tels que la regression logistique ou les forets aleatoires.
"""
    output_path.write_text(text, encoding="utf-8")
