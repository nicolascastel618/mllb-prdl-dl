"""Autoregressive Character-Level Language Models (Area 3: Generative AI).

Builds directly on:
  - MLLB_Pytorch_RNN_TextGeneration.ipynb (CharLSTM on Alice's Adventures in Wonderland)
  - TODO_Notebook_04_Simple_Transformer.ipynb (SimpleTransformerLM, upgraded here with
    learned positional embeddings and a causal lower-triangular attention mask -> CharMiniGPT)

Adds proper chronological train/validation splitting to report validation perplexity,
and quantitative diversity evaluation across Greedy, Temperature, and Top-k sampling.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Same public-domain text (Lewis Carroll, Alice's Adventures in Wonderland)
ALICE_GUTENBERG_URL = "https://www.gutenberg.org/files/11/11-0.txt"
ALICE_GDRIVE_URL = "https://drive.google.com/uc?export=download&id=1wG4PUnoYVUKrsaWgyWepSacUiYNNDEvM"


def download_alice_text(data_dir: str | Path = "data") -> str:
    """Download and clean Alice's Adventures in Wonderland (lowercase ASCII)."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    txt_path = data_dir / "alice_wonderland.txt"

    if not txt_path.exists():
        raw = None
        for url in (ALICE_GDRIVE_URL, ALICE_GUTENBERG_URL):
            try:
                resp = requests.get(url, timeout=30)
                resp.raise_for_status()
                text = resp.text
                if "alice" in text.lower() and len(text) > 50_000:
                    raw = text
                    break
            except Exception as exc:
                print(f"Download attempt from {url} failed: {exc}")
        if raw is None:
            raise RuntimeError("Could not download Alice in Wonderland corpus.")

        # Strip Gutenberg boilerplate if downloaded from Gutenberg
        start_marker = "*** START OF THE PROJECT GUTENBERG"
        end_marker = "*** END OF THE PROJECT GUTENBERG"
        if start_marker in raw:
            raw = raw.split(start_marker, 1)[1]
            raw = raw.split("\n", 1)[1]
        if end_marker in raw:
            raw = raw.split(end_marker, 1)[0]

        # Normalize to lowercase ASCII matching the class notebook (~45 chars)
        raw = raw.replace("\r\n", "\n").replace("\r", "\n").lower()
        raw = raw.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"').replace("—", "-")
        raw = raw.encode("ascii", "ignore").decode("ascii").strip()
        txt_path.write_text(raw, encoding="utf-8")
        print(f"Saved Alice corpus ({len(raw):,} chars) to {txt_path}")

    return txt_path.read_text(encoding="utf-8")


def build_char_datasets(
    raw_text: str,
    seq_len: int = 80,
    stride: int = 2,
    val_fraction: float = 0.1,
) -> Dict:
    """Build character vocabulary and chronological train/validation next-char windows."""
    chars = sorted(list(set(raw_text)))
    char_to_int = {c: i for i, c in enumerate(chars)}
    int_to_char = {i: c for i, c in enumerate(chars)}
    encoded = [char_to_int[c] for c in raw_text]

    split_idx = int(len(encoded) * (1.0 - val_fraction))
    train_ids = encoded[:split_idx]
    val_ids = encoded[split_idx:]

    def make_windows(ids: List[int], step: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for i in range(0, len(ids) - seq_len, step):
            xs.append(ids[i : i + seq_len])
            ys.append(ids[i + 1 : i + seq_len + 1])  # full shifted sequence for causal LM
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    X_tr, Y_tr = make_windows(train_ids, step=stride)
    X_va, Y_va = make_windows(val_ids, step=seq_len // 2)  # non-overlapping-ish clean val eval

    return {
        "chars": chars,
        "vocab_size": len(chars),
        "char_to_int": char_to_int,
        "int_to_char": int_to_char,
        "seq_len": seq_len,
        "train_ds": TensorDataset(X_tr, Y_tr),
        "val_ds": TensorDataset(X_va, Y_va),
        "train_text": raw_text[:split_idx],
        "val_text": raw_text[split_idx:],
        "n_chars": len(raw_text),
    }


class CharLSTM(nn.Module):
    """Character-level LSTM LM extending MLLB_Pytorch_RNN_TextGeneration.ipynb.

    Predicts the next character at EVERY position in the sequence (teacher forcing),
    which gives seq_len supervision signals per window and matches GPT-style training.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 32,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T) -> logits: (B, T, V)
        e = self.embedding(x)
        out, _ = self.lstm(e)
        return self.fc(self.drop(out))


class CausalSelfAttentionBlock(nn.Module):
    """Pre-LN Transformer decoder block with strict causal (look-ahead) mask."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, max_len: int, dropout: float = 0.1
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.ln1 = nn.LayerNorm(d_model)
        self.W_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

        # Lower-triangular causal mask: position i can only attend to <= i
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.W_qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:T, :T], -1e9)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        attn_out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, T, D)

        x = x + self.drop(self.W_o(attn_out))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class CharMiniGPT(nn.Module):
    """Causal character-level Transformer LM (Mini-GPT).

    Upgrades TODO_Notebook_04_Simple_Transformer.ipynb with:
      1. Learned positional embeddings (so token order is known)
      2. Strict causal attention mask (preventing future-token leakage during training)
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int = 80,
        d_model: int = 96,
        num_heads: int = 4,
        d_ff: int = 192,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.max_len = max_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                CausalSelfAttentionBlock(d_model, num_heads, d_ff, max_len, dropout)
                for _ in range(num_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.drop(self.token_emb(x) + self.pos_emb(pos))
        for block in self.blocks:
            h = block(h)
        return self.head(self.ln_f(h))


def train_char_lm(
    name: str,
    model: nn.Module,
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 2e-3,
) -> Dict:
    """Train character LM and track train/val Cross-Entropy loss and perplexity."""
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {"train_loss": [], "val_loss": [], "val_ppl": []}
    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item() * xb.size(0)
            tr_n += xb.size(0)
        tr_loss /= tr_n

        model.eval()
        va_loss, va_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                va_loss += loss.item() * xb.size(0)
                va_n += xb.size(0)
        va_loss /= va_n
        va_ppl = math.exp(va_loss)

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(va_loss))
        history["val_ppl"].append(float(va_ppl))

        if va_loss < best_val:
            best_val = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(
                f"[{name}] epoch {epoch:2d}/{epochs} | "
                f"tr_loss={tr_loss:.4f} | val_loss={va_loss:.4f} | val_ppl={va_ppl:.2f}"
            )

    elapsed = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return {
        "name": name,
        "trainable_params": int(n_params),
        "best_val_loss": float(best_val),
        "best_val_ppl": float(math.exp(best_val)),
        "final_train_loss": float(history["train_loss"][-1]),
        "train_time_sec": float(elapsed),
        "history": history,
    }


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    greedy: bool = False,
) -> int:
    """Select next token index via greedy argmax or temperature + top-k sampling."""
    if greedy or temperature <= 0.0:
        return int(torch.argmax(logits).item())
    scaled = logits / temperature
    if top_k is not None and top_k < scaled.numel():
        kth = torch.topk(scaled, top_k).values[-1]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


@torch.no_grad()
def generate_text(
    model: nn.Module,
    seed_text: str,
    char_to_int: Dict[str, int],
    int_to_char: Dict[int, str],
    seq_len: int,
    device: torch.device,
    n_generate: int = 300,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    greedy: bool = False,
    seed: int = 42,
) -> str:
    """Autoregressive character generation loop."""
    torch.manual_seed(seed)
    model.eval()
    pattern = [char_to_int[c] for c in seed_text.lower() if c in char_to_int]
    generated = []

    for _ in range(n_generate):
        ctx = pattern[-seq_len:]
        x = torch.tensor([ctx], dtype=torch.long, device=device)
        logits = model(x)[0, -1, :].cpu()
        next_id = sample_from_logits(logits, temperature=temperature, top_k=top_k, greedy=greedy)
        generated.append(int_to_char[next_id])
        pattern.append(next_id)

    return "".join(generated)


def compute_text_diversity(text: str, vocab_words: set) -> Dict[str, float]:
    """Compute quantitative diversity and lexical validity metrics on generated text."""
    # Unique character 4-gram ratio (measures repetition vs variety)
    if len(text) >= 4:
        grams = [text[i : i + 4] for i in range(len(text) - 3)]
        unique_4gram_ratio = len(set(grams)) / len(grams)
    else:
        unique_4gram_ratio = 0.0

    # Fraction of generated alphabetic words that exist in the Alice vocabulary
    words = [w.strip(".,!?;:\"'()-") for w in text.split()]
    words = [w for w in words if w.isalpha() and len(w) >= 2]
    if words:
        in_vocab_word_ratio = sum(1 for w in words if w in vocab_words) / len(words)
    else:
        in_vocab_word_ratio = 0.0

    return {
        "unique_4gram_ratio": float(unique_4gram_ratio),
        "in_vocab_word_ratio": float(in_vocab_word_ratio),
        "n_words": len(words),
    }
