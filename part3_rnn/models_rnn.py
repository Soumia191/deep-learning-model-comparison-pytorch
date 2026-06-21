"""Modeles recurrentiels pour la Partie 3."""

from __future__ import annotations

import torch
from torch import nn


class _BaseLanguageModel(nn.Module):
    """Base commune pour les modeles de langage recurrentiels."""

    recurrent_cls: type[nn.RNNBase]

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 96,
        num_layers: int = 1,
        pad_idx: int = 0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.recurrent = self.recurrent_cls(
            embedding_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        outputs, _ = self.recurrent(embedded)
        return self.output(self.dropout(outputs))


class SimpleRNNLanguageModel(_BaseLanguageModel):
    """Modele de langage avec RNN simple."""

    recurrent_cls = nn.RNN


class LSTMLanguageModel(_BaseLanguageModel):
    """Modele de langage avec LSTM."""

    recurrent_cls = nn.LSTM


class GRULanguageModel(_BaseLanguageModel):
    """Modele de langage avec GRU."""

    recurrent_cls = nn.GRU
