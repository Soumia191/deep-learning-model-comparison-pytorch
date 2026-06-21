"""Entrainement complet de la Partie 2 : MLP vs CNN sur Fashion-MNIST."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd
import torch

from manual_ops import compute_conv2d_output_size, compute_pool2d_output_size
from models_cnn import ImageMLP, ImprovedCNN, LeNetCNN
from utils_cnn import (
    collect_predictions,
    compute_metrics,
    create_dataloaders,
    plot_confusion_matrix,
    plot_feature_maps,
    plot_history,
    save_classification_report,
    save_comparison_table,
    set_seed,
    train_one_model,
    verify_manual_operations,
)


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
DATA_DIR = BASE_DIR / "data"


def build_experiments() -> list[Dict[str, object]]:
    """Definit les experiences demandees."""
    return [
        {"name": "mlp_simple", "family": "MLP", "model": ImageMLP()},
        {
            "name": "cnn_lenet_padding0",
            "family": "CNN",
            "model": LeNetCNN(padding=0, stride=1, pooling="max", filters=(16, 32), use_1x1=False),
            "padding": 0,
            "stride": 1,
            "pooling": "max",
            "filters": "16/32",
            "conv_1x1": False,
        },
        {
            "name": "cnn_lenet_padding1",
            "family": "CNN",
            "model": LeNetCNN(padding=1, stride=1, pooling="max", filters=(16, 32), use_1x1=False),
            "padding": 1,
            "stride": 1,
            "pooling": "max",
            "filters": "16/32",
            "conv_1x1": False,
        },
        {
            "name": "cnn_lenet_stride2",
            "family": "CNN",
            "model": LeNetCNN(padding=1, stride=2, pooling="max", filters=(16, 32), use_1x1=False),
            "padding": 1,
            "stride": 2,
            "pooling": "max",
            "filters": "16/32",
            "conv_1x1": False,
        },
        {
            "name": "cnn_lenet_avgpool",
            "family": "CNN",
            "model": LeNetCNN(padding=1, stride=1, pooling="avg", filters=(16, 32), use_1x1=False),
            "padding": 1,
            "stride": 1,
            "pooling": "avg",
            "filters": "16/32",
            "conv_1x1": False,
        },
        {
            "name": "cnn_lenet_filters32_64",
            "family": "CNN",
            "model": LeNetCNN(padding=1, stride=1, pooling="max", filters=(32, 64), use_1x1=False),
            "padding": 1,
            "stride": 1,
            "pooling": "max",
            "filters": "32/64",
            "conv_1x1": False,
        },
        {
            "name": "cnn_lenet_with_1x1",
            "family": "CNN",
            "model": LeNetCNN(padding=1, stride=1, pooling="max", filters=(32, 64), use_1x1=True),
            "padding": 1,
            "stride": 1,
            "pooling": "max",
            "filters": "32/64",
            "conv_1x1": True,
        },
        {"name": "cnn_improved", "family": "CNN", "model": ImprovedCNN()},
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Partie 2 CNN - Fashion-MNIST")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--quick", action="store_true", help="Utilise un sous-ensemble equilibre pour test rapide.")
    args = parser.parse_args()

    set_seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilise : {device}")

    train_loader, val_loader, test_loader, split_info = create_dataloaders(
        DATA_DIR,
        batch_size=args.batch_size,
        seed=42,
        quick=args.quick,
    )
    pd.DataFrame([split_info]).to_csv(RESULTS_DIR / "split_sizes_cnn.csv", index=False)

    manual_check = verify_manual_operations(RESULTS_DIR / "manual_ops_check.json")
    size_rows = compute_size_examples()
    pd.DataFrame(size_rows).to_csv(RESULTS_DIR / "output_size_calculations.csv", index=False)
    print("Operations manuelles comparees a PyTorch :", manual_check)

    comparison_rows = []
    best_score = -1.0
    best_payload = None
    best_history = None
    best_name = ""
    best_cnn_state = None
    best_cnn_name = ""
    best_cnn_score = -1.0

    for experiment in build_experiments():
        name = str(experiment["name"])
        model = experiment["model"]
        print(f"\nEntrainement : {name}")
        history = train_one_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            learning_rate=1e-3,
        )
        plot_history(history, RESULTS_DIR / f"training_curves_{name}.png", name)

        y_true, y_pred = collect_predictions(model, test_loader, device)
        metrics = compute_metrics(y_true, y_pred)
        plot_confusion_matrix(y_true, y_pred, RESULTS_DIR / f"confusion_matrix_{name}.png", f"Confusion - {name}")

        row = {
            "experiment": name,
            "family": experiment.get("family", ""),
            "padding": experiment.get("padding", ""),
            "stride": experiment.get("stride", ""),
            "pooling": experiment.get("pooling", ""),
            "filters": experiment.get("filters", ""),
            "conv_1x1": experiment.get("conv_1x1", ""),
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "best_val_accuracy": max(history["val_acc"]),
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss": history["val_loss"][-1],
            "saved_model_path": "",
        }
        comparison_rows.append(row)

        if metrics["f1_score"] > best_score:
            best_score = metrics["f1_score"]
            best_history = history
            best_name = name
            best_payload = {
                "model_state_dict": model.state_dict(),
                "experiment": name,
                "metrics": metrics,
                "epochs": args.epochs,
            }

        if experiment.get("family") == "CNN" and metrics["f1_score"] > best_cnn_score:
            best_cnn_score = metrics["f1_score"]
            best_cnn_name = name
            best_cnn_state = model.state_dict()

    if best_payload is None or best_history is None:
        raise RuntimeError("Aucun modele n'a ete entraine correctement.")

    best_model_path = RESULTS_DIR / "best_cnn_model.pth"
    torch.save(best_payload, best_model_path)
    for row in comparison_rows:
        if row["experiment"] == best_payload["experiment"]:
            row["saved_model_path"] = str(best_model_path)

    comparison = save_comparison_table(comparison_rows, RESULTS_DIR / "comparison_results_cnn.csv")
    best_row = comparison.iloc[0]

    best_model = rebuild_model_from_name(str(best_row["experiment"]))
    best_model.load_state_dict(torch.load(best_model_path, map_location=device)["model_state_dict"])
    best_model.to(device)
    y_true_best, y_pred_best = collect_predictions(best_model, test_loader, device)
    save_classification_report(y_true_best, y_pred_best, RESULTS_DIR / "classification_report_cnn.txt")
    plot_confusion_matrix(
        y_true_best,
        y_pred_best,
        RESULTS_DIR / "confusion_matrix_cnn.png",
        f"Matrice de confusion - meilleur modele ({best_name})",
    )
    plot_history(best_history, RESULTS_DIR / "training_curves_cnn.png", f"Meilleur modele ({best_name})")
    feature_model = best_model
    if not hasattr(feature_model, "features") and best_cnn_state is not None:
        feature_model = rebuild_model_from_name(best_cnn_name)
        feature_model.load_state_dict(best_cnn_state)
        feature_model.to(device)
    plot_feature_maps(feature_model, test_loader, device, RESULTS_DIR / "feature_maps.png")
    write_analysis(best_row, comparison, BASE_DIR / "analysis_part2_cnn.md", args.quick)
    write_analysis(best_row, comparison, RESULTS_DIR / "analysis_part2_cnn.md", args.quick)

    display_columns = [
        "experiment",
        "family",
        "padding",
        "stride",
        "pooling",
        "filters",
        "conv_1x1",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "saved_model_path",
    ]
    print("\nTableau comparatif final :")
    print(comparison[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResultats sauvegardes dans {RESULTS_DIR}")


def rebuild_model_from_name(name: str) -> torch.nn.Module:
    """Reconstruit le meilleur modele pour recharger son state_dict."""
    for experiment in build_experiments():
        if experiment["name"] == name:
            return experiment["model"]
    raise ValueError(f"Experience inconnue : {name}")


def compute_size_examples() -> list[Dict[str, object]]:
    return [
        {
            "operation": "conv",
            "input": 28,
            "kernel": 3,
            "padding": 0,
            "stride": 1,
            "output": compute_conv2d_output_size(28, 3, padding=0, stride=1),
        },
        {
            "operation": "conv",
            "input": 28,
            "kernel": 3,
            "padding": 1,
            "stride": 1,
            "output": compute_conv2d_output_size(28, 3, padding=1, stride=1),
        },
        {
            "operation": "conv",
            "input": 28,
            "kernel": 3,
            "padding": 1,
            "stride": 2,
            "output": compute_conv2d_output_size(28, 3, padding=1, stride=2),
        },
        {
            "operation": "pool",
            "input": 28,
            "kernel": 2,
            "padding": 0,
            "stride": 2,
            "output": compute_pool2d_output_size(28, 2, padding=0, stride=2),
        },
    ]


def write_analysis(best_row: pd.Series, comparison: pd.DataFrame, output_path: Path, quick: bool) -> None:
    mlp_row = comparison[comparison["family"] == "MLP"].iloc[0]
    text = f"""# Analyse academique - Partie 2 CNN

## Objectif experimental

Cette partie compare un MLP simple et plusieurs CNN sur Fashion-MNIST. Les images sont normalisees, puis separees en ensembles d'entrainement, de validation et de test. Le meilleur modele observe est `{best_row['experiment']}` avec une accuracy de {best_row['accuracy']:.4f}, une precision macro de {best_row['precision']:.4f}, un recall macro de {best_row['recall']:.4f} et un F1-score macro de {best_row['f1_score']:.4f}. Le MLP obtient pour comparaison un F1-score macro de {mlp_row['f1_score']:.4f}.

## MLP vs CNN

Un MLP traite l'image comme un vecteur de 784 pixels. Cette transformation detruit la structure spatiale locale : deux pixels voisins dans l'image ne sont plus explicitement representes comme voisins dans le modele. Un CNN est plus adapte aux images, car ses filtres apprennent des motifs locaux, partagent leurs poids sur toute l'image et construisent progressivement des representations plus abstraites. Cette propriete reduit le nombre de parametres et exploite mieux les invariances locales.

## Operations manuelles

La correlation croisee 2D applique un noyau sur des fenetres locales sans retourner le filtre, ce qui correspond a l'operation utilisee par `Conv2d` dans PyTorch. Le max pooling conserve la valeur dominante d'une region et favorise les activations fortes. L'average pooling calcule une moyenne locale et produit une representation plus lisse. Les implementations manuelles ont ete comparees a PyTorch dans `manual_ops_check.json`.

## Padding, stride, pooling, filtres et convolution 1x1

Le padding preserve les bords et peut maintenir une taille spatiale plus grande, par exemple une convolution 3x3 sur une image 28x28 produit 26x26 sans padding et 28x28 avec padding 1. Le stride reduit plus rapidement la resolution ; avec stride 2, la meme convolution produit une sortie 14x14. Le pooling diminue aussi la taille spatiale et introduit une forme de robustesse aux petites translations. Augmenter les filtres de 16/32 a 32/64 augmente la capacite du modele, mais aussi le cout de calcul. La convolution 1x1 combine les canaux sans changer la resolution spatiale ; elle sert a enrichir ou reorganiser les representations inter-canaux.

## Interpretation des resultats

Les resultats sauvegardes dans `comparison_results_cnn.csv` permettent d'observer l'effet de chaque configuration. En general, les CNN devraient mieux performer que le MLP, car ils conservent la geometrie des images. Les variantes avec davantage de filtres ou une architecture amelioree peuvent obtenir un meilleur score, mais elles peuvent aussi surapprendre si le nombre d'epochs augmente sans regularisation suffisante.

## Limites

Les experiences restent volontairement simples afin de rester lisibles et executables sur CPU sous Windows. Le nombre d'epochs est limite, aucune augmentation de donnees n'est appliquee, et l'optimisation des hyperparametres reste partielle. Une validation croisee, une recherche systematique du taux d'apprentissage, une augmentation d'images et un suivi plus fin du surapprentissage amelioreraient la robustesse de l'etude.

Mode quick utilise : {quick}.
"""
    output_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
