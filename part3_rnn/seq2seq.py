"""Mini Seq2Seq encodeur-decodeur avec greedy decoding et beam search."""

from __future__ import annotations

import math

import torch
from torch import nn


class Encoder(nn.Module):
    """Encodeur recurrent GRU."""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, pad_idx: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(source)
        _, hidden = self.rnn(embedded)
        return hidden


class Decoder(nn.Module):
    """Decodeur recurrent GRU."""

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, pad_idx: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
        self.rnn = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward_step(self, input_token: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(input_token.unsqueeze(1))
        output, hidden = self.rnn(embedded, hidden)
        logits = self.output(output.squeeze(1))
        return logits, hidden


class Seq2Seq(nn.Module):
    """Modele Seq2Seq avec teacher forcing pendant l'entrainement."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        src_pad_idx: int,
        tgt_pad_idx: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(src_vocab_size, embedding_dim, hidden_dim, src_pad_idx)
        self.decoder = Decoder(tgt_vocab_size, embedding_dim, hidden_dim, tgt_pad_idx)

    def forward(self, source: torch.Tensor, target_input: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(source)
        logits = []
        decoder_input = target_input[:, 0]
        for step in range(target_input.shape[1]):
            step_logits, hidden = self.decoder.forward_step(decoder_input, hidden)
            logits.append(step_logits.unsqueeze(1))
            if step + 1 < target_input.shape[1]:
                decoder_input = target_input[:, step + 1]
        return torch.cat(logits, dim=1)


def greedy_decode(
    model: Seq2Seq,
    source: torch.Tensor,
    bos_idx: int,
    eos_idx: int,
    max_len: int,
    device: torch.device,
) -> list[int]:
    model.eval()
    source = source.unsqueeze(0).to(device)
    generated = []
    with torch.no_grad():
        hidden = model.encoder(source)
        current = torch.tensor([bos_idx], dtype=torch.long, device=device)
        for _ in range(max_len):
            logits, hidden = model.decoder.forward_step(current, hidden)
            next_token = int(torch.argmax(logits, dim=-1).item())
            if next_token == eos_idx:
                break
            generated.append(next_token)
            current = torch.tensor([next_token], dtype=torch.long, device=device)
    return generated


def beam_search_decode(
    model: Seq2Seq,
    source: torch.Tensor,
    bos_idx: int,
    eos_idx: int,
    max_len: int,
    beam_width: int,
    device: torch.device,
) -> list[int]:
    model.eval()
    source = source.unsqueeze(0).to(device)
    with torch.no_grad():
        initial_hidden = model.encoder(source)
        beams = [([bos_idx], 0.0, initial_hidden)]
        completed: list[tuple[list[int], float]] = []
        for _ in range(max_len):
            candidates = []
            for tokens, score, hidden in beams:
                current = torch.tensor([tokens[-1]], dtype=torch.long, device=device)
                logits, next_hidden = model.decoder.forward_step(current, hidden)
                log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)
                top_scores, top_indices = torch.topk(log_probs, beam_width)
                for log_prob, token in zip(top_scores.tolist(), top_indices.tolist()):
                    new_tokens = tokens + [int(token)]
                    new_score = score + float(log_prob)
                    if int(token) == eos_idx:
                        completed.append((new_tokens, new_score))
                    else:
                        candidates.append((new_tokens, new_score, next_hidden.clone()))
            if not candidates:
                break
            beams = sorted(candidates, key=lambda item: item[1] / math.sqrt(len(item[0])), reverse=True)[:beam_width]
        if completed:
            best_tokens = sorted(completed, key=lambda item: item[1] / math.sqrt(len(item[0])), reverse=True)[0][0]
        else:
            best_tokens = beams[0][0]
    return [token for token in best_tokens[1:] if token != eos_idx]
