from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

try:
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
except ModuleNotFoundError:
    SmoothingFunction = None
    sentence_bleu = None

from utils import DATA_DIR, METRICS_DIR, ensure_dirs, get_device, save_json, set_seed


PAD = "<pad>"
SOS = "<sos>"
EOS = "<eos>"
UNK = "<unk>"


DEFAULT_PAIRS = [
    ("i am a student", "je suis un etudiant"),
    ("i like deep learning", "j aime le deep learning"),
    ("he reads a book", "il lit un livre"),
    ("she drinks water", "elle boit de l eau"),
    ("we love science", "nous aimons la science"),
    ("they play football", "ils jouent au football"),
    ("good morning", "bonjour"),
    ("good night", "bonne nuit"),
    ("how are you", "comment vas tu"),
    ("thank you", "merci"),
    ("the cat sleeps", "le chat dort"),
    ("the dog runs", "le chien court"),
    ("this model learns", "ce modele apprend"),
    ("the result is good", "le resultat est bon"),
    ("we train a network", "nous entrainons un reseau"),
    ("the image is small", "l image est petite"),
    ("data are important", "les donnees sont importantes"),
    ("the sequence is long", "la sequence est longue"),
    ("i write code", "j ecris du code"),
    ("the computer is fast", "l ordinateur est rapide"),
]


def tokenize(text: str) -> list[str]:
    text = text.lower().strip()
    text = re.sub(r"[^a-zA-Z0-9'\s]", " ", text)
    return [token for token in text.split() if token]


class Vocabulary:
    def __init__(self) -> None:
        self.itos = [PAD, SOS, EOS, UNK]
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}

    def add_sentence(self, sentence: str) -> None:
        for token in tokenize(sentence):
            if token not in self.stoi:
                self.stoi[token] = len(self.itos)
                self.itos.append(token)

    def encode(self, sentence: str, add_special: bool = True) -> list[int]:
        ids = [self.stoi.get(token, self.stoi[UNK]) for token in tokenize(sentence)]
        return [self.stoi[SOS], *ids, self.stoi[EOS]] if add_special else ids

    def decode(self, ids: list[int]) -> str:
        tokens = []
        for idx in ids:
            token = self.itos[idx]
            if token == EOS:
                break
            if token not in {PAD, SOS}:
                tokens.append(token)
        return " ".join(tokens)

    def __len__(self) -> int:
        return len(self.itos)


def load_pairs(path: Path | None = None) -> list[tuple[str, str]]:
    if path and path.exists():
        pairs = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                src, tgt = line.split("\t")[:2]
                pairs.append((src.strip(), tgt.strip()))
        if pairs:
            return pairs
    sample_path = DATA_DIR / "fra_eng_sample.tsv"
    if not sample_path.exists():
        sample_path.write_text("\n".join(f"{src}\t{tgt}" for src, tgt in DEFAULT_PAIRS), encoding="utf-8")
    return DEFAULT_PAIRS


class TranslationDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], src_vocab: Vocabulary, tgt_vocab: Vocabulary) -> None:
        self.examples = [
            (
                torch.tensor(src_vocab.encode(src), dtype=torch.long),
                torch.tensor(tgt_vocab.encode(tgt), dtype=torch.long),
            )
            for src, tgt in pairs
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[idx]


def collate_batch(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
    src, tgt = zip(*batch)
    return (
        pad_sequence(src, batch_first=True, padding_value=0),
        pad_sequence(tgt, batch_first=True, padding_value=0),
    )


class LanguageModel(nn.Module):
    def __init__(self, vocab_size: int, cell_type: str, embedding_dim: int = 64, hidden_dim: int = 96) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[cell_type]
        self.rnn = rnn_cls(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        outputs, _ = self.rnn(emb)
        return self.fc(outputs)


def build_language_batches(pairs: list[tuple[str, str]], vocab: Vocabulary, batch_size: int) -> DataLoader:
    sequences = [torch.tensor(vocab.encode(tgt), dtype=torch.long) for _, tgt in pairs]
    dataset = [(seq[:-1], seq[1:]) for seq in sequences if len(seq) > 2]

    def collate_lm(batch: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = zip(*batch)
        return pad_sequence(x, batch_first=True, padding_value=0), pad_sequence(y, batch_first=True, padding_value=0)

    return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_lm)


def train_language_model(
    cell_type: str,
    loader: DataLoader,
    vocab_size: int,
    device: torch.device,
    epochs: int,
    clip: float,
) -> dict[str, Any]:
    model = LanguageModel(vocab_size, cell_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    losses = []
    grad_norms = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
            loss.backward()
            norm = float(nn.utils.clip_grad_norm_(model.parameters(), clip).detach().cpu())
            optimizer.step()
            total += float(loss.item())
            grad_norms.append(norm)
        losses.append(total / max(1, len(loader)))
    final_loss = losses[-1]
    return {
        "model": cell_type,
        "losses": losses,
        "final_loss": final_loss,
        "perplexity": float(math.exp(min(final_loss, 20))),
        "mean_gradient_norm_before_clipping": float(sum(grad_norms) / max(1, len(grad_norms))),
        "clip_value": clip,
    }


class Encoder(nn.Module):
    def __init__(self, input_dim: int, embedding_dim: int = 64, hidden_dim: int = 96) -> None:
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(self.embedding(src))
        return hidden


class Decoder(nn.Module):
    def __init__(self, output_dim: int, embedding_dim: int = 64, hidden_dim: int = 96) -> None:
        super().__init__()
        self.embedding = nn.Embedding(output_dim, embedding_dim, padding_idx=0)
        self.gru = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, token: torch.Tensor, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token.unsqueeze(1))
        output, hidden = self.gru(embedded, hidden)
        return self.fc(output.squeeze(1)), hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, tgt_sos_idx: int, teacher_forcing_ratio: float = 0.5) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.tgt_sos_idx = tgt_sos_idx
        self.teacher_forcing_ratio = teacher_forcing_ratio

    def forward(self, src: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.fc.out_features
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=src.device)
        hidden = self.encoder(src)
        token = tgt[:, 0]
        for t in range(1, tgt_len):
            logits, hidden = self.decoder(token, hidden)
            outputs[:, t] = logits
            teacher_force = random.random() < self.teacher_forcing_ratio
            token = tgt[:, t] if teacher_force else logits.argmax(dim=1)
        return outputs


def train_seq2seq(
    model: Seq2Seq,
    loader: DataLoader,
    tgt_vocab_size: int,
    device: torch.device,
    epochs: int,
    clip: float,
) -> list[float]:
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    losses = []
    for _ in range(epochs):
        model.train()
        total = 0.0
        for src, tgt in loader:
            src, tgt = src.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(src, tgt)
            loss = criterion(logits[:, 1:].reshape(-1, tgt_vocab_size), tgt[:, 1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            total += float(loss.item())
        losses.append(total / max(1, len(loader)))
    return losses


@torch.no_grad()
def greedy_decode(model: Seq2Seq, src: torch.Tensor, tgt_vocab: Vocabulary, max_len: int = 12) -> list[int]:
    model.eval()
    hidden = model.encoder(src)
    token = torch.tensor([tgt_vocab.stoi[SOS]], device=src.device)
    output_ids = []
    for _ in range(max_len):
        logits, hidden = model.decoder(token, hidden)
        token = logits.argmax(dim=1)
        idx = int(token.item())
        output_ids.append(idx)
        if idx == tgt_vocab.stoi[EOS]:
            break
    return output_ids


@torch.no_grad()
def beam_search_decode(
    model: Seq2Seq,
    src: torch.Tensor,
    tgt_vocab: Vocabulary,
    beam_width: int = 3,
    max_len: int = 12,
) -> list[int]:
    model.eval()
    initial_hidden = model.encoder(src)
    beams = [([tgt_vocab.stoi[SOS]], 0.0, initial_hidden)]
    for _ in range(max_len):
        candidates = []
        for tokens, score, hidden in beams:
            if tokens[-1] == tgt_vocab.stoi[EOS]:
                candidates.append((tokens, score, hidden))
                continue
            token = torch.tensor([tokens[-1]], device=src.device)
            logits, next_hidden = model.decoder(token, hidden)
            log_probs = F_log_softmax(logits)
            values, indices = torch.topk(log_probs, beam_width, dim=1)
            for value, idx in zip(values[0], indices[0]):
                candidates.append((tokens + [int(idx.item())], score + float(value.item()), next_hidden))
        beams = sorted(candidates, key=lambda item: item[1], reverse=True)[:beam_width]
    return beams[0][0][1:]


def F_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits, dim=1)


def compute_bleu(reference: str, candidate: str) -> float:
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not cand_tokens:
        return 0.0
    if sentence_bleu is not None and SmoothingFunction is not None:
        smoothing = SmoothingFunction().method1
        return float(sentence_bleu([ref_tokens], cand_tokens, smoothing_function=smoothing))
    overlap = sum(1 for token in cand_tokens if token in ref_tokens)
    precision = overlap / len(cand_tokens)
    brevity = min(1.0, math.exp(1 - len(ref_tokens) / max(1, len(cand_tokens))))
    return float(precision * brevity)


def main() -> None:
    parser = argparse.ArgumentParser(description="Partie III - RNN, LSTM, GRU et mini Seq2Seq.")
    parser.add_argument("--corpus", type=str, default="")
    parser.add_argument("--epochs-lm", type=int, default=20)
    parser.add_argument("--epochs-seq2seq", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    set_seed(args.seed)
    device = get_device()
    pairs = load_pairs(Path(args.corpus) if args.corpus else None)

    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    for src, tgt in pairs:
        src_vocab.add_sentence(src)
        tgt_vocab.add_sentence(tgt)

    lm_loader = build_language_batches(pairs, tgt_vocab, args.batch_size)
    language_models = [
        train_language_model(cell, lm_loader, len(tgt_vocab), device, args.epochs_lm, args.clip)
        for cell in ("rnn", "lstm", "gru")
    ]

    dataset = TranslationDataset(pairs, src_vocab, tgt_vocab)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    seq2seq = Seq2Seq(
        Encoder(len(src_vocab)),
        Decoder(len(tgt_vocab)),
        tgt_sos_idx=tgt_vocab.stoi[SOS],
        teacher_forcing_ratio=0.55,
    ).to(device)
    seq2seq_losses = train_seq2seq(seq2seq, loader, len(tgt_vocab), device, args.epochs_seq2seq, args.clip)

    examples = []
    for src_text, tgt_text in pairs[:5]:
        src_tensor = torch.tensor([src_vocab.encode(src_text)], dtype=torch.long, device=device)
        greedy = tgt_vocab.decode(greedy_decode(seq2seq, src_tensor, tgt_vocab))
        beam = tgt_vocab.decode(beam_search_decode(seq2seq, src_tensor, tgt_vocab))
        examples.append(
            {
                "source": src_text,
                "reference": tgt_text,
                "greedy": greedy,
                "beam_search": beam,
                "bleu_greedy": compute_bleu(tgt_text, greedy),
                "bleu_beam_search": compute_bleu(tgt_text, beam),
            }
        )

    save_json(
        {
            "part": "RNN, LSTM, GRU and Seq2Seq",
            "dataset": "fra-eng simplified corpus",
            "device": str(device),
            "vocab_sizes": {"source": len(src_vocab), "target": len(tgt_vocab)},
            "language_models": language_models,
            "seq2seq": {
                "cell": "GRU encoder-decoder",
                "teacher_forcing_ratio": 0.55,
                "losses": seq2seq_losses,
                "final_loss": seq2seq_losses[-1],
                "perplexity_proxy": float(math.exp(min(seq2seq_losses[-1], 20))),
                "decoding_examples": examples,
            },
            "theoretical_notes": {
                "chain_rule": "P(x_1,...,x_T)=prod_t P(x_t | x_<t)",
                "bptt": "Backpropagation through time unfolds the recurrent computation graph across sequence positions.",
                "gradient_clipping": f"Gradient norm clipped to {args.clip} to reduce exploding gradients.",
            },
        },
        METRICS_DIR / "rnn_seq2seq_metrics.json",
    )
    print(f"Saved sequence metrics to {METRICS_DIR / 'rnn_seq2seq_metrics.json'}")


if __name__ == "__main__":
    main()
