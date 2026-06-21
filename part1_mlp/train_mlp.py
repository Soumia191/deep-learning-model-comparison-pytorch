"""Entrainement complet de la Partie 1 : MLP sur Breast Cancer Wisconsin."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from models_mlp import CustomMLP, build_sequential_mlp, initialize_weights
from utils_mlp import (
    collect_predictions,
    compute_metrics,
    inspect_model,
    load_and_explore_data,
    plot_confusion_matrix,
    plot_history,
    prepare_dataloaders,
    save_classification_report,
    save_comparison_table,
    set_seed,
    train_one_model,
    write_academic_analysis,
)


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def build_model(model_type: str, input_dim: int) -> torch.nn.Module:
    """Fabrique un modele selon le type demande."""
    if model_type == "sequential":
        return build_sequential_mlp(input_dim=input_dim)
    if model_type == "custom":
        return CustomMLP(input_dim=input_dim)
    raise ValueError(f"Type de modele inconnu : {model_type}")


def main() -> None:
    set_seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilise : {device}")

    x, y = load_and_explore_data(RESULTS_DIR)
    train_loader, val_loader, test_loader, _, split_sizes = prepare_dataloaders(x, y, seed=42)
    pd.DataFrame([split_sizes]).to_csv(RESULTS_DIR / "split_sizes.csv", index=False)
    print(
        "Verification preprocessing : split stratifie avec random_state=42, "
        "scaler fit sur X_train puis transform sur X_val/X_test."
    )

    input_dim = x.shape[1]
    model_types = ["sequential", "custom"]
    initializations = ["gaussian", "constant", "xavier"]
    comparison_rows = []
    best_score = -1.0
    best_payload = None
    best_run_name = None
    best_history = None

    for model_type in model_types:
        for initialization in initializations:
            run_name = f"{model_type}_{initialization}"
            print(f"\nEntrainement : {run_name}")

            model = build_model(model_type, input_dim)
            initialize_weights(model, initialization)
            inspect_model(model, RESULTS_DIR, run_name)

            history = train_one_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                device=device,
                epochs=80,
                learning_rate=1e-3,
            )
            plot_history(history, RESULTS_DIR / f"training_curves_{run_name}.png", run_name)

            y_true, y_pred = collect_predictions(model, test_loader, device)
            metrics = compute_metrics(y_true, y_pred)
            plot_confusion_matrix(
                y_true,
                y_pred,
                RESULTS_DIR / f"confusion_matrix_{run_name}.png",
                f"Matrice de confusion - {run_name}",
            )

            row = {
                "model": model_type,
                "initialization": initialization,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "saved_model_path": "",
                "val_accuracy": max(history["val_acc"]),
                "final_train_loss": history["train_loss"][-1],
                "final_val_loss": history["val_loss"][-1],
            }
            comparison_rows.append(row)

            if metrics["f1_score"] > best_score:
                best_score = metrics["f1_score"]
                best_run_name = run_name
                best_history = history
                best_payload = {
                    "model_state_dict": model.state_dict(),
                    "model_type": model_type,
                    "initialization": initialization,
                    "input_dim": input_dim,
                    "metrics": metrics,
                }

    if best_payload is None or best_run_name is None or best_history is None:
        raise RuntimeError("Aucun modele n'a ete entraine correctement.")

    best_model_path = RESULTS_DIR / "best_model.pth"
    torch.save(best_payload, best_model_path)
    for row in comparison_rows:
        if row["model"] == best_payload["model_type"] and row["initialization"] == best_payload["initialization"]:
            row["saved_model_path"] = str(best_model_path)

    comparison = save_comparison_table(comparison_rows, RESULTS_DIR / "comparison_results.csv")
    best_row = comparison.iloc[0]
    print(f"\nMeilleur modele sauvegarde : {best_model_path}")

    loaded_payload = torch.load(best_model_path, map_location=device)
    loaded_model = build_model(loaded_payload["model_type"], loaded_payload["input_dim"])
    loaded_model.load_state_dict(loaded_payload["model_state_dict"])
    loaded_model.to(device)

    y_true_loaded, y_pred_loaded = collect_predictions(loaded_model, test_loader, device)
    loaded_metrics = compute_metrics(y_true_loaded, y_pred_loaded)
    pd.DataFrame([loaded_metrics]).to_csv(RESULTS_DIR / "reloaded_model_metrics.csv", index=False)
    save_classification_report(y_true_loaded, y_pred_loaded, RESULTS_DIR / "classification_report.txt")
    plot_confusion_matrix(
        y_true_loaded,
        y_pred_loaded,
        RESULTS_DIR / "confusion_matrix.png",
        f"Matrice de confusion - meilleur modele ({best_run_name})",
    )
    plot_history(best_history, RESULTS_DIR / "training_curves.png", f"Meilleur modele ({best_run_name})")

    write_academic_analysis(best_row, RESULTS_DIR / "analysis_part1_mlp.md")
    display_columns = [
        "model",
        "initialization",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "saved_model_path",
    ]
    print("\nTableau comparatif final :")
    print(comparison[display_columns].to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResultats sauvegardes dans {RESULTS_DIR / 'comparison_results.csv'}")
    print(f"Rapport de classification sauvegarde dans {RESULTS_DIR / 'classification_report.txt'}")
    print(f"Matrice de confusion sauvegardee dans {RESULTS_DIR / 'confusion_matrix.png'}")
    print(f"Courbes loss/accuracy sauvegardees dans {RESULTS_DIR / 'training_curves.png'}")
    print("\nAnalyse critique sauvegardee dans results/analysis_part1_mlp.md")


if __name__ == "__main__":
    main()
