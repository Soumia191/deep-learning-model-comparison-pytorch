"""Partie 3 : modeles recurrentiels et traduction Seq2Seq sur corpus anglais-francais."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn

from models_rnn import GRULanguageModel, LSTMLanguageModel, SimpleRNNLanguageModel
from seq2seq import Seq2Seq, beam_search_decode, greedy_decode
from utils_text import (
    LanguageModelDataset,
    TranslationDataset,
    Vocabulary,
    load_parallel_corpus,
    make_lm_loader,
    make_translation_loader,
    safe_perplexity,
    save_vocab,
    set_seed,
    simple_bleu,
    tokenize,
    token_accuracy,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "fra_eng_small.csv"
RESULTS_DIR = BASE_DIR / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description="Partie 3 RNN - langage et Seq2Seq")
    parser.add_argument("--lm-epochs", type=int, default=6)
    parser.add_argument("--seq2seq-epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--quick", action="store_true", help="Execution rapide de verification.")
    args = parser.parse_args()
    if args.quick:
        args.lm_epochs = 2
        args.seq2seq_epochs = 3

    set_seed(42)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device utilise : {device}")

    sources, targets = load_parallel_corpus(DATA_PATH)
    train_pairs, val_pairs, test_pairs = split_for_experiment(sources, targets)
    src_vocab = Vocabulary.build(tokenize(source) for source, _ in train_pairs)
    tgt_vocab = Vocabulary.build(tokenize(target) for _, target in train_pairs)
    save_vocab(src_vocab, RESULTS_DIR / "source_vocab.csv")
    save_vocab(tgt_vocab, RESULTS_DIR / "target_vocab.csv")

    lm_train_sentences = [target for _, target in train_pairs]
    lm_val_sentences = [target for _, target in val_pairs]
    lm_train_dataset = LanguageModelDataset(lm_train_sentences, tgt_vocab)
    lm_val_dataset = LanguageModelDataset(lm_val_sentences, tgt_vocab)
    lm_train_loader = make_lm_loader(lm_train_dataset, tgt_vocab.pad_idx, args.batch_size, shuffle=True)
    lm_val_loader = make_lm_loader(lm_val_dataset, tgt_vocab.pad_idx, args.batch_size, shuffle=False)

    lm_results, histories, best_payload = run_language_model_experiments(
        tgt_vocab=tgt_vocab,
        train_loader=lm_train_loader,
        val_loader=lm_val_loader,
        device=device,
        epochs=args.lm_epochs,
    )
    comparison = pd.DataFrame(lm_results).sort_values(by="val_perplexity")
    comparison.to_csv(RESULTS_DIR / "comparison_results_rnn.csv", index=False)
    torch.save(best_payload, RESULTS_DIR / "best_rnn_model.pth")
    plot_lm_curves(histories, RESULTS_DIR / "training_curves_rnn.png", metric="loss")
    plot_lm_curves(histories, RESULTS_DIR / "perplexity_curves.png", metric="perplexity")

    clipping_report = run_gradient_clipping_experiment(
        tgt_vocab=tgt_vocab,
        train_loader=lm_train_loader,
        val_loader=lm_val_loader,
        device=device,
    )
    (RESULTS_DIR / "gradient_clipping_comparison.txt").write_text(clipping_report, encoding="utf-8")

    seq2seq_results = run_seq2seq_experiment(
        train_pairs=train_pairs,
        val_pairs=val_pairs,
        test_pairs=test_pairs,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        batch_size=args.batch_size,
        epochs=args.seq2seq_epochs,
        device=device,
    )

    write_analysis(
        comparison=comparison,
        seq2seq_bleu=seq2seq_results["bleu"],
        output_path=BASE_DIR / "analysis_part3_rnn.md",
        quick=args.quick,
    )
    print("\nComparaison modeles de langage :")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nResultats sauvegardes dans {RESULTS_DIR}")


def split_for_experiment(
    sources: list[str],
    targets: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    from utils_text import split_pairs

    return split_pairs(sources, targets, seed=42, train_ratio=0.80, val_ratio=0.10)


def build_lm(model_name: str, vocab_size: int, pad_idx: int) -> nn.Module:
    models = {
        "SimpleRNN": SimpleRNNLanguageModel,
        "LSTM": LSTMLanguageModel,
        "GRU": GRULanguageModel,
    }
    return models[model_name](vocab_size=vocab_size, pad_idx=pad_idx)


def run_language_model_experiments(
    tgt_vocab: Vocabulary,
    train_loader,
    val_loader,
    device: torch.device,
    epochs: int,
) -> tuple[list[Dict[str, object]], dict[str, dict[str, list[float]]], dict[str, object]]:
    results = []
    histories = {}
    best_loss = float("inf")
    best_payload: dict[str, object] = {}
    for model_name in ["SimpleRNN", "LSTM", "GRU"]:
        print(f"\nModele de langage : {model_name}")
        model = build_lm(model_name, len(tgt_vocab), tgt_vocab.pad_idx)
        start = time.perf_counter()
        history = train_lm(model, train_loader, val_loader, tgt_vocab.pad_idx, device, epochs, clip_norm=1.0)
        elapsed = time.perf_counter() - start
        histories[model_name] = history
        final_val_loss = history["val_loss"][-1]
        result = {
            "model": model_name,
            "train_loss": history["train_loss"][-1],
            "val_loss": final_val_loss,
            "val_accuracy_token": history["val_acc"][-1],
            "val_perplexity": safe_perplexity(final_val_loss),
            "training_time_seconds": elapsed,
            "avg_gradient_norm": history["grad_norm"][-1],
            "gradient_clipping": True,
        }
        results.append(result)
        if final_val_loss < best_loss:
            best_loss = final_val_loss
            best_payload = {
                "model_name": model_name,
                "model_state_dict": model.state_dict(),
                "vocab_size": len(tgt_vocab),
                "pad_idx": tgt_vocab.pad_idx,
                "val_loss": final_val_loss,
            }
    return results, histories, best_payload


def train_lm(
    model: nn.Module,
    train_loader,
    val_loader,
    pad_idx: int,
    device: torch.device,
    epochs: int,
    clip_norm: float | None,
) -> dict[str, list[float]]:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "grad_norm": []}
    model.to(device)
    for _ in range(epochs):
        model.train()
        losses = []
        accuracies = []
        grad_norms = []
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm) if clip_norm else compute_grad_norm(model)
            if clip_norm is None:
                optimizer.step()
            else:
                optimizer.step()
            losses.append(loss.item())
            accuracies.append(token_accuracy(logits.detach(), targets, pad_idx))
            grad_norms.append(float(total_norm))
        val_loss, val_acc = evaluate_lm(model, val_loader, criterion, pad_idx, device)
        history["train_loss"].append(float(sum(losses) / len(losses)))
        history["train_acc"].append(float(sum(accuracies) / len(accuracies)))
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["grad_norm"].append(float(sum(grad_norms) / len(grad_norms)))
    return history


def compute_grad_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += parameter.grad.detach().data.norm(2).item() ** 2
    return total ** 0.5


def evaluate_lm(model: nn.Module, loader, criterion, pad_idx: int, device: torch.device) -> tuple[float, float]:
    model.eval()
    losses = []
    accuracies = []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            logits = model(inputs)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            losses.append(loss.item())
            accuracies.append(token_accuracy(logits, targets, pad_idx))
    return float(sum(losses) / len(losses)), float(sum(accuracies) / len(accuracies))


def run_gradient_clipping_experiment(tgt_vocab: Vocabulary, train_loader, val_loader, device: torch.device) -> str:
    lines = ["Experience gradient clipping sur GRU pendant 2 epochs\n"]
    summaries = []
    for label, clip_norm in [("sans clipping", None), ("avec clipping norm=1.0", 1.0)]:
        model = GRULanguageModel(vocab_size=len(tgt_vocab), pad_idx=tgt_vocab.pad_idx)
        history = train_lm(model, train_loader, val_loader, tgt_vocab.pad_idx, device, epochs=2, clip_norm=clip_norm)
        summaries.append((label, history))
        lines.append(
            f"{label}: train_loss={history['train_loss'][-1]:.4f}, "
            f"val_loss={history['val_loss'][-1]:.4f}, "
            f"perplexity={safe_perplexity(history['val_loss'][-1]):.4f}, "
            f"grad_norm_moyenne={history['grad_norm'][-1]:.4f}"
        )
    lines.append("\nInterpretation: le clipping borne la norme des gradients avant optimizer.step().")
    lines.append("Sur ce petit corpus, l'effet est surtout pedagogique; il aide a prevenir des gradients instables sur des sequences plus longues.")
    return "\n".join(lines)


def run_seq2seq_experiment(
    train_pairs,
    val_pairs,
    test_pairs,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    batch_size: int,
    epochs: int,
    device: torch.device,
) -> dict[str, float]:
    train_dataset = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    val_dataset = TranslationDataset(val_pairs, src_vocab, tgt_vocab)
    train_loader = make_translation_loader(train_dataset, src_vocab.pad_idx, tgt_vocab.pad_idx, batch_size, shuffle=True)
    val_loader = make_translation_loader(val_dataset, src_vocab.pad_idx, tgt_vocab.pad_idx, batch_size, shuffle=False)
    model = Seq2Seq(len(src_vocab), len(tgt_vocab), src_vocab.pad_idx, tgt_vocab.pad_idx)
    history = train_seq2seq(model, train_loader, val_loader, tgt_vocab.pad_idx, device, epochs)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "src_vocab_size": len(src_vocab),
            "tgt_vocab_size": len(tgt_vocab),
            "src_pad_idx": src_vocab.pad_idx,
            "tgt_pad_idx": tgt_vocab.pad_idx,
            "val_loss": history["val_loss"][-1],
        },
        RESULTS_DIR / "best_seq2seq_model.pth",
    )
    examples, bleu = evaluate_seq2seq_examples(model, test_pairs, src_vocab, tgt_vocab, device)
    (RESULTS_DIR / "seq2seq_examples.txt").write_text("\n".join(examples), encoding="utf-8")
    (RESULTS_DIR / "seq2seq_results.txt").write_text(
        f"Validation loss finale: {history['val_loss'][-1]:.4f}\n"
        f"Perplexite validation: {safe_perplexity(history['val_loss'][-1]):.4f}\n"
        f"BLEU simplifie moyen sur exemples test: {bleu:.4f}\n",
        encoding="utf-8",
    )
    return {"bleu": bleu}


def train_seq2seq(model: Seq2Seq, train_loader, val_loader, pad_idx: int, device: torch.device, epochs: int) -> dict[str, list[float]]:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = {"train_loss": [], "val_loss": []}
    model.to(device)
    for _ in range(epochs):
        model.train()
        losses = []
        for source, target in train_loader:
            source, target = source.to(device), target.to(device)
            optimizer.zero_grad()
            logits = model(source, target[:, :-1])
            expected = target[:, 1:]
            loss = criterion(logits.reshape(-1, logits.shape[-1]), expected.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        history["train_loss"].append(float(sum(losses) / len(losses)))
        history["val_loss"].append(evaluate_seq2seq_loss(model, val_loader, criterion, device))
    return history


def evaluate_seq2seq_loss(model: Seq2Seq, loader, criterion, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for source, target in loader:
            source, target = source.to(device), target.to(device)
            logits = model(source, target[:, :-1])
            expected = target[:, 1:]
            losses.append(criterion(logits.reshape(-1, logits.shape[-1]), expected.reshape(-1)).item())
    return float(sum(losses) / len(losses))


def evaluate_seq2seq_examples(
    model: Seq2Seq,
    test_pairs,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    device: torch.device,
) -> tuple[list[str], float]:
    lines = []
    bleu_scores = []
    for source_text, target_text in test_pairs[:12]:
        source_ids = torch.tensor(src_vocab.encode(tokenize(source_text), add_bos=True, add_eos=True), dtype=torch.long)
        greedy_ids = greedy_decode(model, source_ids, tgt_vocab.bos_idx, tgt_vocab.eos_idx, max_len=12, device=device)
        beam_ids = beam_search_decode(model, source_ids, tgt_vocab.bos_idx, tgt_vocab.eos_idx, max_len=12, beam_width=3, device=device)
        reference = tokenize(target_text)
        greedy_tokens = tgt_vocab.decode(greedy_ids)
        beam_tokens = tgt_vocab.decode(beam_ids)
        bleu_scores.append(simple_bleu(reference, beam_tokens))
        lines.append(
            f"EN: {source_text}\n"
            f"FR reference: {target_text}\n"
            f"Greedy: {' '.join(greedy_tokens)}\n"
            f"Beam search: {' '.join(beam_tokens)}\n"
            f"BLEU simplifie beam: {bleu_scores[-1]:.4f}\n"
        )
    return lines, float(sum(bleu_scores) / max(len(bleu_scores), 1))


def plot_lm_curves(histories: dict[str, dict[str, list[float]]], output_path: Path, metric: str) -> None:
    if metric == "loss":
        plt.figure(figsize=(11, 4))
        plt.subplot(1, 2, 1)
        for model_name, history in histories.items():
            plt.plot(range(1, len(history["train_loss"]) + 1), history["train_loss"], marker="o", label=model_name)
        plt.xlabel("Epoch")
        plt.ylabel("Train loss")
        plt.title("Train loss")
        plt.legend()
        plt.subplot(1, 2, 2)
        for model_name, history in histories.items():
            plt.plot(range(1, len(history["val_loss"]) + 1), history["val_loss"], marker="o", label=model_name)
        plt.xlabel("Epoch")
        plt.ylabel("Validation loss")
        plt.title("Validation loss")
        plt.legend()
    else:
        plt.figure(figsize=(8, 5))
        for model_name, history in histories.items():
            values = [safe_perplexity(loss) for loss in history["val_loss"]]
            plt.plot(range(1, len(values) + 1), values, marker="o", label=model_name)
        plt.xlabel("Epoch")
        plt.ylabel("Validation perplexity")
        plt.title("Validation perplexity")
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def write_analysis(comparison: pd.DataFrame, seq2seq_bleu: float, output_path: Path, quick: bool) -> None:
    best = comparison.iloc[0]
    text = f"""# Analyse academique - Partie 3 RNN

## Objectif probabiliste d'un modele de langage

Un modele de langage estime la probabilite d'une sequence de tokens. Pour une phrase w1,...,wT, l'objectif probabiliste repose sur la regle de chaine : P(w1,...,wT)=produit_t P(wt | w1,...,w(t-1)). Dans l'experience, chaque modele recurrent apprend donc a predire le prochain token a partir des tokens precedents.

## Perplexite

La perplexite est l'exponentielle de la cross-entropie moyenne. Une perplexite faible indique que le modele attribue une probabilite plus elevee aux tokens observes. Le meilleur modele de langage observe est `{best['model']}` avec une validation loss de {best['val_loss']:.4f} et une perplexite de {best['val_perplexity']:.4f}.

## RNN vs LSTM vs GRU

Le RNN simple transmet un etat cache recurrent, mais il peine souvent a conserver des dependances longues a cause de gradients instables. Le LSTM ajoute des portes et une cellule memoire qui controlent l'ecriture, l'oubli et la lecture de l'information. Le GRU simplifie ce mecanisme avec moins de portes, ce qui peut donner un bon compromis entre performance, stabilite et cout de calcul.

## BPTT et gradient clipping

PyTorch applique automatiquement la retropropagation a travers le temps lorsque les modules recurrentiels sont utilises dans un graphe de calcul. La loss finale est retropropagee a travers les pas temporels deroules implicitement. Le gradient clipping avec `torch.nn.utils.clip_grad_norm_` limite la norme des gradients avant la mise a jour des poids, ce qui reduit le risque d'explosion des gradients.

## Preparation textuelle

Les phrases sont tokenisees en lowercase avec separation par espaces. Les vocabulaires source et cible contiennent les tokens speciaux <pad>, <unk>, <bos> et <eos>. Les phrases sont encodees en indices, completees par padding dans les mini-lots, et le token <pad> est masque dans `CrossEntropyLoss(ignore_index=pad_idx)`.

## Seq2Seq et teacher forcing

Le modele de traduction utilise un encodeur GRU qui resume la phrase anglaise dans un etat cache, puis un decodeur GRU qui genere la phrase francaise. Pendant l'entrainement, le teacher forcing fournit au decodeur le token cible precedent, ce qui stabilise l'apprentissage sur un petit corpus.

## Greedy decoding, beam search et BLEU

Le greedy decoding choisit le token le plus probable a chaque etape. Il est rapide mais peut rester bloque dans un choix local. Le beam search conserve plusieurs hypotheses et choisit la sequence ayant le meilleur score normalise. Le BLEU simplifie mesure le recouvrement d'unigrammes et de bigrammes avec la reference. Le BLEU moyen observe sur les exemples de test est {seq2seq_bleu:.4f}.

## Question de synthese

Les architectures recurrentes permettent de modeliser efficacement une sequence reelle en partageant des parametres sur le temps et en maintenant un etat cache qui resume le contexte. Le passage du RNN simple vers LSTM ou GRU se justifie par la necessite de mieux controler la memoire et les gradients. Pour une traduction, la prediction token par token ne suffit plus : il faut encoder une sequence source complete puis decoder une sequence cible potentiellement de longueur differente. Le schema encodeur-decodeur repond a cette contrainte et rend possible la generation conditionnelle.

## Limites observees

Le corpus fra-eng simplifie reste petit, repetitif et limite lexicalement. Les traductions montrent le fonctionnement de l'architecture mais ne representent pas une performance industrielle. Les modeles n'utilisent ni attention, ni sous-mots, ni grand corpus. Les resultats dependent aussi du faible nombre d'epochs choisi pour rester compatible CPU Windows.

Mode quick utilise : {quick}.
"""
    output_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
