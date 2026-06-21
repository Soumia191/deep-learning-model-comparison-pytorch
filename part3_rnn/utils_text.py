"""Preparation textuelle et metriques pour la Partie 3."""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tokenize(text: str) -> list[str]:
    """Tokenisation whitespace/lowercase volontairement simple."""
    return str(text).lower().strip().split()


@dataclass
class Vocabulary:
    stoi: dict[str, int]
    itos: list[str]

    @classmethod
    def build(cls, tokenized_sentences: Iterable[Sequence[str]], min_freq: int = 1) -> "Vocabulary":
        counter: Counter[str] = Counter()
        for sentence in tokenized_sentences:
            counter.update(sentence)
        itos = list(SPECIAL_TOKENS)
        for token, freq in sorted(counter.items()):
            if freq >= min_freq and token not in SPECIAL_TOKENS:
                itos.append(token)
        stoi = {token: index for index, token in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    @property
    def pad_idx(self) -> int:
        return self.stoi[PAD]

    @property
    def unk_idx(self) -> int:
        return self.stoi[UNK]

    @property
    def bos_idx(self) -> int:
        return self.stoi[BOS]

    @property
    def eos_idx(self) -> int:
        return self.stoi[EOS]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str], add_bos: bool = True, add_eos: bool = True) -> list[int]:
        ids = []
        if add_bos:
            ids.append(self.bos_idx)
        ids.extend(self.stoi.get(token, self.unk_idx) for token in tokens)
        if add_eos:
            ids.append(self.eos_idx)
        return ids

    def decode(self, ids: Sequence[int], stop_at_eos: bool = True) -> list[str]:
        tokens = []
        for index in ids:
            token = self.itos[int(index)] if int(index) < len(self.itos) else UNK
            if token == EOS and stop_at_eos:
                break
            if token not in SPECIAL_TOKENS:
                tokens.append(token)
        return tokens


def load_parallel_corpus(csv_path: Path) -> tuple[list[str], list[str]]:
    dataframe = pd.read_csv(csv_path)
    if not {"source_en", "target_fr"}.issubset(dataframe.columns):
        raise ValueError("Le CSV doit contenir les colonnes source_en et target_fr.")
    return dataframe["source_en"].astype(str).tolist(), dataframe["target_fr"].astype(str).tolist()


def split_pairs(
    sources: list[str],
    targets: list[str],
    seed: int = 42,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    pairs = list(zip(sources, targets))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    train_end = int(len(pairs) * train_ratio)
    val_end = train_end + int(len(pairs) * val_ratio)
    return pairs[:train_end], pairs[train_end:val_end], pairs[val_end:]


class LanguageModelDataset(Dataset):
    """Dataset de prediction du prochain token."""

    def __init__(self, sentences: Sequence[str], vocab: Vocabulary) -> None:
        self.samples = [vocab.encode(tokenize(sentence), add_bos=True, add_eos=True) for sentence in sentences]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.samples[index]
        return torch.tensor(encoded[:-1], dtype=torch.long), torch.tensor(encoded[1:], dtype=torch.long)


class TranslationDataset(Dataset):
    """Dataset anglais vers francais."""

    def __init__(self, pairs: Sequence[tuple[str, str]], src_vocab: Vocabulary, tgt_vocab: Vocabulary) -> None:
        self.samples = [
            (
                src_vocab.encode(tokenize(source), add_bos=True, add_eos=True),
                tgt_vocab.encode(tokenize(target), add_bos=True, add_eos=True),
            )
            for source, target in pairs
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        source, target = self.samples[index]
        return torch.tensor(source, dtype=torch.long), torch.tensor(target, dtype=torch.long)


def pad_sequences(sequences: Sequence[torch.Tensor], pad_idx: int) -> torch.Tensor:
    max_length = max(sequence.numel() for sequence in sequences)
    batch = torch.full((len(sequences), max_length), pad_idx, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        batch[row, : sequence.numel()] = sequence
    return batch


def lm_collate_fn(batch: Sequence[tuple[torch.Tensor, torch.Tensor]], pad_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, targets = zip(*batch)
    return pad_sequences(inputs, pad_idx), pad_sequences(targets, pad_idx)


def translation_collate_fn(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor]],
    src_pad_idx: int,
    tgt_pad_idx: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    sources, targets = zip(*batch)
    return pad_sequences(sources, src_pad_idx), pad_sequences(targets, tgt_pad_idx)


def make_lm_loader(dataset: Dataset, pad_idx: int, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=lambda batch: lm_collate_fn(batch, pad_idx))


def make_translation_loader(
    dataset: Dataset,
    src_pad_idx: int,
    tgt_pad_idx: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: translation_collate_fn(batch, src_pad_idx, tgt_pad_idx),
    )


def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, pad_idx: int) -> float:
    predictions = torch.argmax(logits, dim=-1)
    mask = targets != pad_idx
    if mask.sum().item() == 0:
        return 0.0
    return (predictions[mask] == targets[mask]).float().mean().item()


def safe_perplexity(loss: float) -> float:
    return float(math.exp(min(loss, 20.0)))


def simple_bleu(reference: Sequence[str], hypothesis: Sequence[str], max_n: int = 2) -> float:
    """BLEU simplifie avec precisions n-grammes 1 et 2 et penalite de brievete."""
    if not hypothesis:
        return 0.0
    precisions = []
    for n in range(1, max_n + 1):
        ref_counts = Counter(tuple(reference[i : i + n]) for i in range(max(len(reference) - n + 1, 0)))
        hyp_counts = Counter(tuple(hypothesis[i : i + n]) for i in range(max(len(hypothesis) - n + 1, 0)))
        if not hyp_counts:
            precisions.append(0.0)
            continue
        overlap = sum(min(count, ref_counts[ngram]) for ngram, count in hyp_counts.items())
        precisions.append((overlap + 1.0) / (sum(hyp_counts.values()) + 1.0))
    brevity = 1.0 if len(hypothesis) > len(reference) else math.exp(1.0 - len(reference) / max(len(hypothesis), 1))
    return float(brevity * math.exp(sum(math.log(p) for p in precisions) / max_n))


def save_vocab(vocab: Vocabulary, path: Path) -> None:
    pd.DataFrame({"token": vocab.itos, "index": range(len(vocab))}).to_csv(path, index=False)
