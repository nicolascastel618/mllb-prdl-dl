"""Experiment 02: Core Deep Learning Architectures & Mandatory Ablation Studies on IMDb.

Runs all 5 core architectures on the EXACT SAME unified IMDb split (31,500 train /
3,500 val / 15,000 test, MAX_VOCAB=20,000, MAX_LEN=200, EMBED_DIM=64, SEED=42) plus
7 targeted ablation studies grounded directly in the MLLB notebook exercises:

Core Progression:
  1. Dense Baseline (Masked Mean-Pool Embeddings + MLP)
  2. 1D-CNN (Multi-kernel [3, 4, 5] + Global Max Pooling, Dropout=0.3)
  3. LSTM (Unidirectional, pre-padded — matching class notebook)
  4. GRU + Masked Additive Attention (Bahdanau)
  5. PyTorch Transformer Encoder (Pre-LN, 4 heads, Positional Emb, Padding Mask)

Mandatory Ablations:
  A1. Regularization on 1D-CNN: Dropout=0.0 vs Dropout=0.3
  A2. LSTM padding direction: Post-Padded (unmasked) vs Pre-Padded
  A3. Attention ablations (from MLLB GRU_Attention Cell 69):
      - GRU Last-State only (no attention)
      - GRU + Unmasked Attention (quantifies padding attention leakage!)
      - Attention-Only on embeddings (Weighted BoW, no GRU)
  A4. Transformer ablations:
      - Post-LayerNorm vs Pre-LayerNorm
      - No Positional Embeddings vs Learned Positional Embeddings

Produces:
  - results/02_core_models_results.json
  - figures/fig04_core_learning_curves.png
  - figures/fig05_core_roc_and_cm.png
  - figures/fig06_ablations_summary.png
  - figures/fig07_attention_interpretability_and_leakage.png
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_imdb import encode_and_pad, prepare_imdb_dataloaders
from src.models_clf import (
    DenseEmbeddingBaseline,
    SentimentGRUAttention,
    SentimentLSTM,
    TextCNN,
    TransformerClassifier,
)
from src.train_eval import fit_and_evaluate, get_device, set_seed

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

SEED = 42
MAX_VOCAB = 20_000
MAX_LEN = 200
EMBED_DIM = 64
BATCH_SIZE = 256
EPOCHS = 5


@torch.no_grad()
def measure_padding_attention_mass(model, test_loader, device, max_real_len=60):
    """Measure average attention mass wasted on <PAD> tokens for short test reviews."""
    model.eval()
    pad_masses = []
    for xb, _ in test_loader:
        xb = xb.to(device)
        mask = xb != 0
        lengths = mask.sum(dim=1)
        short_idx = lengths <= max_real_len
        if short_idx.any():
            _, alpha = model(xb[short_idx], return_attention=True)
            pad_mask = ~mask[short_idx]
            pad_mass = (alpha * pad_mask.float()).sum(dim=1)
            pad_masses.extend(pad_mass.cpu().tolist())
    return float(np.mean(pad_masses)) if pad_masses else 0.0


def main() -> None:
    fig_dir = ROOT / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    device = get_device()
    print(f"Running Experiment 02 on device: {device}")

    data_post = prepare_imdb_dataloaders(
        ROOT / "data", max_vocab=MAX_VOCAB, max_len=MAX_LEN, padding="post", batch_size=BATCH_SIZE, seed=SEED
    )
    data_pre = prepare_imdb_dataloaders(
        ROOT / "data", max_vocab=MAX_VOCAB, max_len=MAX_LEN, padding="pre", batch_size=BATCH_SIZE, seed=SEED
    )
    vocab_size = data_post["vocab_size"]
    vocab = data_post["vocab"]

    core_runs = {}
    ablation_runs = {}

    # ---------------- CORE ARCHITECTURES ----------------
    print("\n================ CORE ARCHITECTURES ================")
    set_seed(SEED)
    core_runs["Dense (MeanPool MLP)"] = fit_and_evaluate(
        "Dense (MeanPool MLP)",
        DenseEmbeddingBaseline(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, dropout=0.3),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )

    set_seed(SEED)
    core_runs["1D-CNN (Multi-Kernel)"] = fit_and_evaluate(
        "1D-CNN (Multi-Kernel)",
        TextCNN(vocab_size, embed_dim=EMBED_DIM, num_filters=48, kernel_sizes=(3, 4, 5), dropout=0.3),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=2e-3,
    )

    set_seed(SEED)
    core_runs["LSTM (Pre-Padded)"] = fit_and_evaluate(
        "LSTM (Pre-Padded)",
        SentimentLSTM(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, bidirectional=False, dropout=0.3),
        data_pre["train_loader"], data_pre["val_loader"], data_pre["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )

    set_seed(SEED)
    core_runs["GRU + Masked Attention"] = fit_and_evaluate(
        "GRU + Masked Attention",
        SentimentGRUAttention(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, attn_dim=32, dropout=0.3, mode="gru_attn_masked"),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )

    set_seed(SEED)
    core_runs["Transformer (Pre-LN)"] = fit_and_evaluate(
        "Transformer (Pre-LN)",
        TransformerClassifier(
            vocab_size, max_len=MAX_LEN, d_model=EMBED_DIM, num_heads=4,
            d_ff=128, num_layers=1, dropout=0.2, use_pos_emb=True, norm_first=True
        ),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=2e-3,
    )

    # ---------------- MANDATORY ABLATIONS ----------------
    print("\n================ ABLATION STUDIES ================")

    # A1: CNN Dropout ablation (0.0 vs 0.3)
    set_seed(SEED)
    ablation_runs["CNN (Dropout=0.0)"] = fit_and_evaluate(
        "CNN (Dropout=0.0)",
        TextCNN(vocab_size, embed_dim=EMBED_DIM, num_filters=48, kernel_sizes=(3, 4, 5), dropout=0.0),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=2e-3,
    )

    # A2: LSTM padding side ablation (post-padded unmasked vs pre-padded)
    set_seed(SEED)
    ablation_runs["LSTM (Post-Padded, Unmasked)"] = fit_and_evaluate(
        "LSTM (Post-Padded, Unmasked)",
        SentimentLSTM(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, bidirectional=False, dropout=0.3),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )

    # A3: Attention ablations (Exercises 1, 2, 3 from MLLB GRU_Attention notebook)
    set_seed(SEED)
    ablation_runs["GRU Last-State (No Attention)"] = fit_and_evaluate(
        "GRU Last-State (No Attention)",
        SentimentGRUAttention(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, attn_dim=32, dropout=0.3, mode="gru_last"),
        data_pre["train_loader"], data_pre["val_loader"], data_pre["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )
    set_seed(SEED)
    ablation_runs["GRU + Unmasked Attention"] = fit_and_evaluate(
        "GRU + Unmasked Attention",
        SentimentGRUAttention(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, attn_dim=32, dropout=0.3, mode="gru_attn_unmasked"),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )
    set_seed(SEED)
    ablation_runs["Attention-Only (No GRU, Weighted BoW)"] = fit_and_evaluate(
        "Attention-Only (No GRU, Weighted BoW)",
        SentimentGRUAttention(vocab_size, embed_dim=EMBED_DIM, hidden_dim=64, attn_dim=32, dropout=0.3, mode="attn_only"),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=3e-3,
    )

    # A4: Transformer ablations (Post-LN vs Pre-LN, No Positional Embeddings)
    set_seed(SEED)
    ablation_runs["Transformer (Post-LN)"] = fit_and_evaluate(
        "Transformer (Post-LN)",
        TransformerClassifier(
            vocab_size, max_len=MAX_LEN, d_model=EMBED_DIM, num_heads=4,
            d_ff=128, num_layers=1, dropout=0.2, use_pos_emb=True, norm_first=False
        ),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=2e-3,
    )
    set_seed(SEED)
    ablation_runs["Transformer (No Pos. Emb.)"] = fit_and_evaluate(
        "Transformer (No Pos. Emb.)",
        TransformerClassifier(
            vocab_size, max_len=MAX_LEN, d_model=EMBED_DIM, num_heads=4,
            d_ff=128, num_layers=1, dropout=0.2, use_pos_emb=False, norm_first=True
        ),
        data_post["train_loader"], data_post["val_loader"], data_post["test_loader"],
        device, epochs=EPOCHS, lr=2e-3,
    )

    # Measure padding attention leakage on short reviews (<= 60 words)
    masked_pad_mass = measure_padding_attention_mass(
        core_runs["GRU + Masked Attention"]["model"], data_post["test_loader"], device
    )
    unmasked_pad_mass = measure_padding_attention_mass(
        ablation_runs["GRU + Unmasked Attention"]["model"], data_post["test_loader"], device
    )
    print(
        f"\nPadding attention leakage on short reviews (<=60 words): "
        f"Masked={masked_pad_mass*100:.4f}% vs Unmasked={unmasked_pad_mass*100:.2f}%"
    )

    # ---------------- FIGURES ----------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    ep_x = np.arange(1, EPOCHS + 1)
    for name, run in core_runs.items():
        h = run["metrics"]["history"]
        axes[0].plot(ep_x, h["val_loss"], marker="o", lw=1.8, label=name)
        axes[1].plot(ep_x, np.array(h["val_acc"]) * 100, marker="o", lw=1.8, label=name)
    axes[0].set_title("Validation Loss Across Core Architectures")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend(fontsize=8.5)
    axes[1].set_title("Validation Accuracy Across Core Architectures")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig04_core_learning_curves.png", dpi=200)
    plt.close()

    best_core_name = max(core_runs, key=lambda k: core_runs[k]["metrics"]["test_acc"])
    best_cm = np.array(core_runs[best_core_name]["metrics"]["confusion_matrix"])

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for name, run in core_runs.items():
        fpr, tpr = run["roc"]
        auc_v = run["metrics"]["test_auc"]
        axes[0].plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc_v:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[0].set_title("ROC Curves on IMDb Test Set (15,000 Reviews)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    sns.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix: {best_core_name}")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("True Label")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig05_core_roc_and_cm.png", dpi=200)
    plt.close()

    ablation_groups = [
        ("CNN Dropout & LSTM Padding", [
            ("CNN Drop=0.3", core_runs["1D-CNN (Multi-Kernel)"]["metrics"]["test_acc"] * 100),
            ("CNN Drop=0.0", ablation_runs["CNN (Dropout=0.0)"]["metrics"]["test_acc"] * 100),
            ("LSTM Pre-Pad", core_runs["LSTM (Pre-Padded)"]["metrics"]["test_acc"] * 100),
            ("LSTM Post-Pad", ablation_runs["LSTM (Post-Padded, Unmasked)"]["metrics"]["test_acc"] * 100),
        ]),
        ("GRU & Attention Ablations", [
            ("GRU + Masked Attn", core_runs["GRU + Masked Attention"]["metrics"]["test_acc"] * 100),
            ("GRU + Unmasked Attn", ablation_runs["GRU + Unmasked Attention"]["metrics"]["test_acc"] * 100),
            ("GRU Last-State", ablation_runs["GRU Last-State (No Attention)"]["metrics"]["test_acc"] * 100),
            ("Attn-Only (No GRU)", ablation_runs["Attention-Only (No GRU, Weighted BoW)"]["metrics"]["test_acc"] * 100),
        ]),
        ("Transformer Ablations", [
            ("Pre-LN + PosEmb", core_runs["Transformer (Pre-LN)"]["metrics"]["test_acc"] * 100),
            ("Post-LN + PosEmb", ablation_runs["Transformer (Post-LN)"]["metrics"]["test_acc"] * 100),
            ("Pre-LN, No PosEmb", ablation_runs["Transformer (No Pos. Emb.)"]["metrics"]["test_acc"] * 100),
        ]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.4))
    palettes = ["#4C72B0", "#55A868", "#8172B3"]
    for ax, (title, items), col in zip(axes, ablation_groups, palettes):
        labels = [it[0] for it in items]
        vals = [it[1] for it in items]
        bars = ax.barh(labels[::-1], vals[::-1], color=col, alpha=0.86, edgecolor="black")
        ax.set_title(title)
        ax.set_xlabel("Test Accuracy (%)")
        lo = max(45.0, min(vals) - 4.0)
        ax.set_xlim(lo, max(vals) + 2.8)
        for bar, v in zip(bars, vals[::-1]):
            ax.text(v + 0.15, bar.get_y() + bar.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig06_ablations_summary.png", dpi=200)
    plt.close()

    # Fig 7: Attention interpretability on a short sample review + padding leakage bar chart
    sample_review = (
        "a wonderful film with brilliant acting and an unforgettable story "
        "although the ending was slightly predictable i loved every minute"
    )
    words = sample_review.split()
    x_sample = torch.from_numpy(encode_and_pad([sample_review], vocab, max_len=MAX_LEN, padding="post")).to(device)

    m_masked = core_runs["GRU + Masked Attention"]["model"]
    m_unmasked = ablation_runs["GRU + Unmasked Attention"]["model"]
    m_masked.eval()
    m_unmasked.eval()
    with torch.no_grad():
        logit_m, alpha_m = m_masked(x_sample, return_attention=True)
        logit_u, alpha_u = m_unmasked(x_sample, return_attention=True)
    prob_m = float(torch.sigmoid(logit_m).item())
    prob_u = float(torch.sigmoid(logit_u).item())
    w_m = alpha_m[0, : len(words)].cpu().numpy()
    w_u_pad_total = float(alpha_u[0, len(words) :].sum().item())

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.3))
    axes[0].bar(range(len(words)), w_m, color="#55A868", edgecolor="black", alpha=0.85)
    axes[0].axhline(1.0 / len(words), color="crimson", ls="--", lw=1.3, label=f"Uniform (1/{len(words)})")
    axes[0].set_xticks(range(len(words)))
    axes[0].set_xticklabels(words, rotation=55, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Attention Weight")
    axes[0].set_title(f"Masked GRU+Attention (P(pos)={prob_m:.3f}, Pad Mass=0.00%)")
    axes[0].legend(fontsize=8.5)

    axes[1].bar(
        ["Masked Attention\n(Pad Weight)", "Unmasked Attention\n(Pad Weight)"],
        [masked_pad_mass * 100, unmasked_pad_mass * 100],
        color=["#55A868", "#C44E52"],
        edgecolor="black",
        alpha=0.88,
        width=0.5,
    )
    axes[1].set_ylabel("Attention Mass on <PAD> Tokens (%)")
    axes[1].set_title("Padding Attention Leakage (Short Test Reviews <= 60 Words)")
    for idx, val in enumerate([masked_pad_mass * 100, unmasked_pad_mass * 100]):
        axes[1].text(idx, val + 0.8, f"{val:.2f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[1].set_ylim(0, max(12.0, unmasked_pad_mass * 100 + 8.0))

    plt.tight_layout()
    plt.savefig(fig_dir / "fig07_attention_interpretability_and_leakage.png", dpi=200)
    plt.close()

    payload = {
        "device": str(device),
        "config": {
            "seed": SEED,
            "max_vocab": MAX_VOCAB,
            "raw_vocab_size": data_post["raw_vocab_size"],
            "token_coverage": data_post["token_coverage"],
            "max_len": MAX_LEN,
            "embed_dim": EMBED_DIM,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
        },
        "core_models": {k: v["metrics"] for k, v in core_runs.items()},
        "ablations": {k: v["metrics"] for k, v in ablation_runs.items()},
        "padding_attention_leakage": {
            "masked_short_reviews_pad_mass": masked_pad_mass,
            "unmasked_short_reviews_pad_mass": unmasked_pad_mass,
            "sample_review_prob_masked": prob_m,
            "sample_review_prob_unmasked": prob_u,
            "sample_review_unmasked_pad_mass": w_u_pad_total,
            "sample_top5_words": [
                [words[i], round(float(w_m[i]), 4)] for i in np.argsort(w_m)[::-1][:5]
            ],
        },
    }
    (res_dir / "02_core_models_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("\nSaved results/02_core_models_results.json and figures 04-07.")


if __name__ == "__main__":
    main()
