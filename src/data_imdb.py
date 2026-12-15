"""Unified IMDb Sentiment Analysis data pipeline.

Builds directly on the MLLB PyTorch notebooks (50,000 IMDb movie reviews,
35,000 train / 15,000 test split) while standardizing preprocessing,
leakage-free vocabulary construction (capped to MAX_VOCAB), deterministic
train/validation splitting, and pre- vs post-padding support.
"""

from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import contractions
import numpy as np
import pandas as pd
import requests
import torch
from bs4 import BeautifulSoup
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset, random_split

IMDB_URL = (
    "https://github.com/dipanjanS/nlp_workshop_dhs18/raw/master/"
    "Unit%2011%20-%20Sentiment%20Analysis%20-%20Unsupervised%20Learning/"
    "movie_reviews.csv.bz2"
)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def strip_html_tags(text: str) -> str:
    """Remove HTML tags (e.g., <br />) inserting spaces to avoid merged words."""
    soup = BeautifulSoup(text, "html.parser")
    for tag in soup(["iframe", "script"]):
        tag.extract()
    stripped = soup.get_text(separator=" ")
    return re.sub(r"[\r|\n|\r\n]+", "\n", stripped)


def remove_accented_chars(text: str) -> str:
    return (
        unicodedata.normalize("NFKD", text)
        .encode("ascii", "ignore")
        .decode("utf-8", "ignore")
    )


def clean_text(text: str) -> str:
    """Normalize a single review: strip HTML, lowercase, expand contractions, keep alnum."""
    text = strip_html_tags(text)
    text = text.translate(str.maketrans("\n\t\r", "   "))
    text = text.lower()
    text = remove_accented_chars(text)
    text = contractions.fix(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def download_and_load_imdb(data_dir: str | Path = "data") -> pd.DataFrame:
    """Download IMDb 50k dataset if not cached locally and return raw DataFrame."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / "movie_reviews.csv.bz2"

    if not raw_path.exists():
        print(f"Downloading IMDb dataset to {raw_path} ...")
        resp = requests.get(IMDB_URL, timeout=60)
        resp.raise_for_status()
        raw_path.write_bytes(resp.content)
        print(f"Downloaded {raw_path.stat().st_size / 1e6:.2f} MB")

    return pd.read_csv(raw_path, compression="bz2")


def load_or_preprocess_imdb(data_dir: str | Path = "data") -> pd.DataFrame:
    """Return DataFrame with raw review, cleaned review, and binary sentiment label."""
    data_dir = Path(data_dir)
    clean_path = data_dir / "imdb_clean.csv"
    if clean_path.exists():
        df = pd.read_csv(clean_path)
        df["clean_review"] = df["clean_review"].fillna("")
        return df

    df = download_and_load_imdb(data_dir)
    print("Cleaning 50,000 IMDb reviews (one-time cache)...")
    # Fast path: only invoke BeautifulSoup when '<' is present (saves ~60% time)
    cleaned = []
    for text in df["review"].astype(str):
        if "<" in text and ">" in text:
            t = strip_html_tags(text)
        else:
            t = text
        t = t.translate(str.maketrans("\n\t\r", "   ")).lower()
        t = remove_accented_chars(t)
        t = contractions.fix(t)
        t = re.sub(r"[^a-z0-9\s]", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        cleaned.append(t)

    df["clean_review"] = cleaned
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["sentiment"]).astype(np.int64)  # negative=0, positive=1
    df.to_csv(clean_path, index=False)
    print(f"Saved cleaned dataset to {clean_path}")
    return df


def build_vocab(
    train_texts: List[str],
    max_vocab: int = 20_000,
) -> Tuple[Dict[str, int], Counter, float]:
    """Build word->index vocabulary strictly on training texts.

    Returns (vocab, word_counts, token_coverage_fraction).
    """
    counts = Counter(w for doc in train_texts for w in doc.split())
    total_tokens = sum(counts.values())

    vocab: Dict[str, int] = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    covered = 0
    for word, freq in counts.most_common(max_vocab - 2):
        vocab[word] = len(vocab)
        covered += freq

    coverage = covered / total_tokens if total_tokens > 0 else 0.0
    return vocab, counts, coverage


def encode_and_pad(
    docs: List[str],
    vocab: Dict[str, int],
    max_len: int = 200,
    padding: str = "post",
) -> np.ndarray:
    """Convert cleaned texts into fixed-length integer ID arrays.

    padding='post': keep first max_len words, pad with 0 at the end (used for masked models).
    padding='pre':  keep last max_len words, pad with 0 at the front (used for unmasked LSTM).
    """
    out = np.zeros((len(docs), max_len), dtype=np.int64)
    unk_id = vocab[UNK_TOKEN]

    for i, doc in enumerate(docs):
        tokens = doc.split()
        if padding == "post":
            ids = [vocab.get(w, unk_id) for w in tokens[:max_len]]
            out[i, : len(ids)] = ids
        elif padding == "pre":
            ids = [vocab.get(w, unk_id) for w in tokens[-max_len:]]
            if ids:
                out[i, max_len - len(ids) :] = ids
        else:
            raise ValueError(f"Unsupported padding mode: {padding}")
    return out


def prepare_imdb_dataloaders(
    data_dir: str | Path = "data",
    max_vocab: int = 20_000,
    max_len: int = 200,
    padding: str = "post",
    batch_size: int = 128,
    seed: int = 42,
) -> dict:
    """Return train/val/test DataLoaders, vocab, and split metadata.

    Follows the exact 35,000 train / 15,000 test split of the MLLB notebooks,
    with a deterministic 90/10 split of the 35,000 into 31,500 train + 3,500 val.
    The vocabulary is fitted ONLY on the 31,500 training reviews (strictly no leakage).
    """
    df = load_or_preprocess_imdb(data_dir)
    full_train_texts = df["clean_review"].iloc[:35_000].tolist()
    full_train_labels = df["label"].iloc[:35_000].to_numpy(dtype=np.float32)
    test_texts = df["clean_review"].iloc[35_000:].tolist()
    test_labels = df["label"].iloc[35_000:].to_numpy(dtype=np.float32)

    # Deterministic 90/10 split indices for train vs val
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(full_train_texts))
    n_val = int(0.1 * len(full_train_texts))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_texts = [full_train_texts[i] for i in train_idx]
    val_texts = [full_train_texts[i] for i in val_idx]
    y_train = full_train_labels[train_idx]
    y_val = full_train_labels[val_idx]

    # Fit vocabulary strictly on the 31,500 training reviews
    vocab, counts, coverage = build_vocab(train_texts, max_vocab=max_vocab)

    X_train = encode_and_pad(train_texts, vocab, max_len=max_len, padding=padding)
    X_val = encode_and_pad(val_texts, vocab, max_len=max_len, padding=padding)
    X_test = encode_and_pad(test_texts, vocab, max_len=max_len, padding=padding)

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(test_labels))

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "vocab": vocab,
        "vocab_size": len(vocab),
        "raw_vocab_size": len(counts) + 2,
        "token_coverage": coverage,
        "test_texts": test_texts,
        "test_labels": test_labels,
        "raw_test_reviews": df["review"].iloc[35_000:].tolist(),
        "max_len": max_len,
        "padding": padding,
    }
