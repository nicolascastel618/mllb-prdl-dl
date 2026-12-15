"""Experiment 04: Autoregressive Generative AI on Alice's Adventures in Wonderland.

Compares two character-level self-supervised autoregressive language models on the
exact same chronological 90/10 train/validation split of Alice in Wonderland:
  1. CharLSTM    (extending MLLB_Pytorch_RNN_TextGeneration.ipynb)
  2. CharMiniGPT (extending TODO_Notebook_04_Simple_Transformer.ipynb with
                  Positional Embeddings + Causal Lower-Triangular Mask)

Evaluates:
  - Training & validation Cross-Entropy loss and Perplexity
  - Next-character probability distributions under Temperature T in {0.2, 0.5, 1.0, 1.5}
    and Top-k in {1, 5, 10}
  - Quantitative text diversity (unique 4-gram ratio, in-vocabulary word ratio) &
    qualitative text samples across Greedy, Temperature, and Top-k sampling.

Produces:
  - results/04_generative_results.json
  - figures/fig10_genai_training_perplexity.png
  - figures/fig11_sampling_distributions_temp_topk.png
  - figures/fig12_sampling_diversity_tradeoff.png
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

from src.gen_text import (
    CharLSTM,
    CharMiniGPT,
    build_char_datasets,
    compute_text_diversity,
    download_alice_text,
    generate_text,
    train_char_lm,
)
from src.train_eval import get_device, set_seed

sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)

SEED = 42
SEQ_LEN = 80
STRIDE = 3
EPOCHS = 12
BATCH_SIZE = 256


def main() -> None:
    fig_dir = ROOT / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    set_seed(SEED)
    device = get_device()
    print(f"Running Experiment 04 (Generative AI) on device: {device}")

    raw_text = download_alice_text(ROOT / "data")
    ds = build_char_datasets(raw_text, seq_len=SEQ_LEN, stride=STRIDE, val_fraction=0.1)
    vocab_words = set(
        w.strip(".,!?;:\"'()-") for w in raw_text.split() if w.strip(".,!?;:\"'()-").isalpha()
    )
    print(
        f"Alice corpus: {ds['n_chars']:,} chars | vocab={ds['vocab_size']} | "
        f"train windows={len(ds['train_ds']):,} | val windows={len(ds['val_ds']):,}"
    )

    # 1. Train CharLSTM
    set_seed(SEED)
    lstm_model = CharLSTM(ds["vocab_size"], embed_dim=32, hidden_dim=256, dropout=0.2)
    lstm_res = train_char_lm(
        "CharLSTM", lstm_model, ds["train_ds"], ds["val_ds"], device, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=2e-3
    )

    # 2. Train CharMiniGPT (Causal Transformer)
    set_seed(SEED)
    gpt_model = CharMiniGPT(
        ds["vocab_size"], max_len=SEQ_LEN, d_model=96, num_heads=4, d_ff=192, num_layers=2, dropout=0.15
    )
    gpt_res = train_char_lm(
        "CharMiniGPT (Causal Transformer)",
        gpt_model,
        ds["train_ds"],
        ds["val_ds"],
        device,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr=2e-3,
    )

    # ---------------- SAMPLING EXPERIMENTS ----------------
    seed_prompt = (
        "alice was beginning to get very tired of sitting by her sister on the "
        "bank, and of having nothing to do: "
    )[-SEQ_LEN:]

    sampling_configs = [
        ("Greedy", dict(greedy=True, temperature=1.0, top_k=None)),
        ("Temp T=0.2", dict(greedy=False, temperature=0.2, top_k=None)),
        ("Temp T=0.5", dict(greedy=False, temperature=0.5, top_k=None)),
        ("Temp T=0.8", dict(greedy=False, temperature=0.8, top_k=None)),
        ("Temp T=1.0", dict(greedy=False, temperature=1.0, top_k=None)),
        ("Temp T=1.3", dict(greedy=False, temperature=1.3, top_k=None)),
        ("Top-k (k=5, T=0.8)", dict(greedy=False, temperature=0.8, top_k=5)),
        ("Top-k (k=10, T=0.8)", dict(greedy=False, temperature=0.8, top_k=10)),
    ]

    samples_out = {"CharLSTM": {}, "CharMiniGPT": {}}
    for m_name, model in [("CharLSTM", lstm_model), ("CharMiniGPT", gpt_model)]:
        for cfg_name, cfg in sampling_configs:
            txt = generate_text(
                model,
                seed_prompt,
                ds["char_to_int"],
                ds["int_to_char"],
                SEQ_LEN,
                device,
                n_generate=260,
                seed=SEED,
                **cfg,
            )
            metrics = compute_text_diversity(txt, vocab_words)
            samples_out[m_name][cfg_name] = {"text": txt, "metrics": metrics}

    # ---------------- FIGURES ----------------
    # Fig 10: Train/Val Loss & Perplexity (CharLSTM vs CharMiniGPT)
    ep = np.arange(1, EPOCHS + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    axes[0].plot(ep, lstm_res["history"]["train_loss"], "--", color="#4C72B0", alpha=0.65, label="CharLSTM Train")
    axes[0].plot(ep, lstm_res["history"]["val_loss"], "o-", color="#4C72B0", lw=2.0, label="CharLSTM Val")
    axes[0].plot(ep, gpt_res["history"]["train_loss"], "--", color="#55A868", alpha=0.65, label="CharMiniGPT Train")
    axes[0].plot(ep, gpt_res["history"]["val_loss"], "s-", color="#55A868", lw=2.0, label="CharMiniGPT Val")
    axes[0].set_title("Character-Level LM Loss on Alice in Wonderland")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8.5)

    axes[1].plot(ep, lstm_res["history"]["val_ppl"], "o-", color="#4C72B0", lw=2.0, label=f"CharLSTM (best={lstm_res['best_val_ppl']:.2f})")
    axes[1].plot(ep, gpt_res["history"]["val_ppl"], "s-", color="#55A868", lw=2.0, label=f"CharMiniGPT (best={gpt_res['best_val_ppl']:.2f})")
    axes[1].set_title("Validation Perplexity: CharLSTM vs. CharMiniGPT")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Perplexity exp(CE)")
    axes[1].legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig10_genai_training_perplexity.png", dpi=200)
    plt.close()

    # Fig 11: Next-character probability distributions across Temperature and Top-k
    gpt_model.eval()
    with torch.no_grad():
        ctx_ids = [ds["char_to_int"][c] for c in seed_prompt if c in ds["char_to_int"]][-SEQ_LEN:]
        logits = gpt_model(torch.tensor([ctx_ids], dtype=torch.long, device=device))[0, -1, :].cpu()

    # Show top-15 characters sorted by raw logit for readable bars
    top_idx = torch.topk(logits, 15).indices.numpy()
    top_chars = [repr(ds["int_to_char"][int(i)])[1:-1] for i in top_idx]

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), sharey=True)
    for ax, temp in zip(axes[0], [0.2, 1.0, 1.5]):
        p = torch.softmax(logits / temp, dim=-1).numpy()[top_idx]
        ax.bar(range(len(top_idx)), p, color="#4C72B0", edgecolor="black", alpha=0.86)
        ax.set_xticks(range(len(top_idx)))
        ax.set_xticklabels(top_chars, fontsize=8.5)
        ax.set_title(f"Temperature Sampling (T = {temp})")
        ax.set_ylabel("Probability")

    for ax, k in zip(axes[1], [1, 5, 10]):
        kth = torch.topk(logits, k).values[-1]
        masked = logits.masked_fill(logits < kth, float("-inf"))
        p = torch.softmax(masked, dim=-1).numpy()[top_idx]
        ax.bar(range(len(top_idx)), p, color="#55A868", edgecolor="black", alpha=0.86)
        ax.set_xticks(range(len(top_idx)))
        ax.set_xticklabels(top_chars, fontsize=8.5)
        ax.set_title(f"Top-k Truncation (k = {k}, T = 1.0)")
        ax.set_ylabel("Probability")

    plt.suptitle("Next-Character Probability Distribution (Top-15 Candidates, CharMiniGPT)", y=1.01, fontsize=11.5)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig11_sampling_distributions_temp_topk.png", dpi=200, bbox_inches="tight")
    plt.close()

    # Fig 12: Diversity vs. Lexical Validity trade-off across Temperatures
    temps = [0.2, 0.5, 0.8, 1.0, 1.3]
    temp_keys = [f"Temp T={t}" for t in temps]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    for m_name, col, mk in [("CharLSTM", "#4C72B0", "o"), ("CharMiniGPT", "#55A868", "s")]:
        uniq = [samples_out[m_name][k]["metrics"]["unique_4gram_ratio"] * 100 for k in temp_keys]
        valid = [samples_out[m_name][k]["metrics"]["in_vocab_word_ratio"] * 100 for k in temp_keys]
        axes[0].plot(temps, uniq, f"{mk}-", lw=2.0, color=col, label=m_name)
        axes[1].plot(temps, valid, f"{mk}-", lw=2.0, color=col, label=m_name)

    axes[0].set_title("Text Diversity vs. Sampling Temperature")
    axes[0].set_xlabel("Temperature (T)")
    axes[0].set_ylabel("Unique Character 4-Gram Ratio (%)")
    axes[0].legend()

    axes[1].set_title("Lexical Coherence vs. Sampling Temperature")
    axes[1].set_xlabel("Temperature (T)")
    axes[1].set_ylabel("In-Corpus Valid Word Ratio (%)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "fig12_sampling_diversity_tradeoff.png", dpi=200)
    plt.close()

    payload = {
        "device": str(device),
        "corpus": {
            "n_chars": ds["n_chars"],
            "vocab_size": ds["vocab_size"],
            "seq_len": SEQ_LEN,
            "stride": STRIDE,
            "n_train_windows": len(ds["train_ds"]),
            "n_val_windows": len(ds["val_ds"]),
            "seed_prompt": seed_prompt,
        },
        "models": {
            "CharLSTM": lstm_res,
            "CharMiniGPT": gpt_res,
        },
        "sampling": samples_out,
    }
    (res_dir / "04_generative_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("\nSaved results/04_generative_results.json and figures 10-12.")


if __name__ == "__main__":
    main()
