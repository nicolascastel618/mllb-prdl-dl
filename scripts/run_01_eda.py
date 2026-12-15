"""Experiment 01: Exploratory Data Analysis (EDA) on the IMDb 50k Movie Reviews dataset.

Produces:
  - results/01_eda_stats.json
  - figures/fig01_imdb_eda_lengths_and_balance.png
  - figures/fig02_imdb_vocab_coverage_zipf.png
  - figures/fig03_imdb_top_discriminative_words.png
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_imdb import build_vocab, load_or_preprocess_imdb

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def main() -> None:
    fig_dir = ROOT / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    df = load_or_preprocess_imdb(ROOT / "data")
    train_df = df.iloc[:35_000]
    test_df = df.iloc[35_000:]

    train_lens = [len(s.split()) for s in train_df["clean_review"]]
    test_lens = [len(s.split()) for s in test_df["clean_review"]]
    pos_lens = [len(s.split()) for s in train_df.loc[train_df["label"] == 1, "clean_review"]]
    neg_lens = [len(s.split()) for s in train_df.loc[train_df["label"] == 0, "clean_review"]]

    vocab_20k, counts, cov_20k = build_vocab(train_df["clean_review"].tolist(), max_vocab=20_000)
    total_tokens = sum(counts.values())
    freqs = np.array([c for _, c in counts.most_common()], dtype=np.float64)
    cum_cov = np.cumsum(freqs) / total_tokens

    # Vocabulary coverage at key cutoffs
    cutoffs = [1_000, 5_000, 10_000, 20_000, 50_000, len(counts)]
    cov_table = {str(k): float(cum_cov[min(k, len(cum_cov)) - 1]) for k in cutoffs}

    # Figure 1: Class balance & review length distributions
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    counts_split = {
        "Train Neg": int((train_df["label"] == 0).sum()),
        "Train Pos": int((train_df["label"] == 1).sum()),
        "Test Neg": int((test_df["label"] == 0).sum()),
        "Test Pos": int((test_df["label"] == 1).sum()),
    }
    colors = ["#4C72B0", "#55A868", "#8172B3", "#64B5CD"]
    axes[0].bar(counts_split.keys(), counts_split.values(), color=colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("Class Balance (Train vs. Test)")
    axes[0].set_ylabel("Number of Reviews")
    axes[0].tick_params(axis="x", rotation=18)
    for idx, val in enumerate(counts_split.values()):
        axes[0].text(idx, val + 350, f"{val:,}", ha="center", va="bottom", fontsize=9)

    axes[1].hist(train_lens, bins=60, range=(0, 1000), color="#4C72B0", alpha=0.75, label="Train")
    axes[1].hist(test_lens, bins=60, range=(0, 1000), color="#DD8452", alpha=0.55, label="Test")
    axes[1].axvline(200, color="crimson", ls="--", lw=1.8, label="MAX_LEN = 200")
    axes[1].axvline(np.median(train_lens), color="black", ls=":", lw=1.6, label=f"Median = {int(np.median(train_lens))}")
    axes[1].set_title("Review Word Length Distribution")
    axes[1].set_xlabel("Words per Review")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(fontsize=8.5)

    axes[2].hist(neg_lens, bins=50, range=(0, 800), density=True, alpha=0.55, color="#C44E52", label="Negative")
    axes[2].hist(pos_lens, bins=50, range=(0, 800), density=True, alpha=0.55, color="#55A868", label="Positive")
    axes[2].axvline(200, color="crimson", ls="--", lw=1.5)
    axes[2].set_title("Length Density by Sentiment Class")
    axes[2].set_xlabel("Words per Review")
    axes[2].set_ylabel("Density")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig01_imdb_eda_lengths_and_balance.png", dpi=200)
    plt.close()

    # Figure 2: Zipf law & cumulative token coverage (justifying MAX_VOCAB=20,000)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ranks = np.arange(1, len(freqs) + 1)
    axes[0].loglog(ranks, freqs, color="#4C72B0", lw=1.8)
    axes[0].axvline(20_000, color="crimson", ls="--", lw=1.5, label="MAX_VOCAB = 20,000")
    axes[0].set_title("Zipf's Law: Word Frequency vs. Rank (Log-Log)")
    axes[0].set_xlabel("Word Rank")
    axes[0].set_ylabel("Frequency in Training Set")
    axes[0].legend()

    axes[1].plot(ranks, cum_cov * 100, color="#55A868", lw=2.0)
    axes[1].axvline(20_000, color="crimson", ls="--", lw=1.5)
    axes[1].axhline(cov_20k * 100, color="crimson", ls=":", lw=1.3)
    axes[1].scatter([20_000], [cov_20k * 100], color="crimson", zorder=5, s=45)
    axes[1].annotate(
        f"20k words -> {cov_20k*100:.2f}% tokens\n(vs. {len(counts):,} total)",
        xy=(20_000, cov_20k * 100),
        xytext=(38_000, cov_20k * 100 - 16),
        arrowprops=dict(arrowstyle="->", color="crimson"),
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="crimson", alpha=0.9),
    )
    axes[1].set_title("Cumulative Token Coverage vs. Vocabulary Cap")
    axes[1].set_xlabel("Vocabulary Size")
    axes[1].set_ylabel("Training Tokens Covered (%)")
    axes[1].set_xlim(0, len(freqs))
    axes[1].set_ylim(50, 101)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig02_imdb_vocab_coverage_zipf.png", dpi=200)
    plt.close()

    # Figure 3: Top log-odds discriminative sentiment words (pure lexical signal check)
    pos_counts = Counter(w for s in train_df.loc[train_df["label"] == 1, "clean_review"] for w in s.split())
    neg_counts = Counter(w for s in train_df.loc[train_df["label"] == 0, "clean_review"] for w in s.split())
    tot_pos = sum(pos_counts.values())
    tot_neg = sum(neg_counts.values())
    log_odds = {}
    for w, total_c in counts.items():
        if total_c >= 150 and w.isalpha() and len(w) >= 3:
            p_pos = (pos_counts[w] + 1.0) / (tot_pos + len(counts))
            p_neg = (neg_counts[w] + 1.0) / (tot_neg + len(counts))
            log_odds[w] = np.log2(p_pos / p_neg)

    top_pos = sorted(log_odds.items(), key=lambda kv: kv[1], reverse=True)[:12]
    top_neg = sorted(log_odds.items(), key=lambda kv: kv[1])[:12]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].barh([w for w, _ in reversed(top_neg)], [-v for _, v in reversed(top_neg)], color="#C44E52", alpha=0.85)
    axes[0].set_title("Top Negative-Associated Words (|Log2-Odds|)")
    axes[0].set_xlabel("Negative Log2-Odds Ratio")

    axes[1].barh([w for w, _ in reversed(top_pos)], [v for _, v in reversed(top_pos)], color="#55A868", alpha=0.85)
    axes[1].set_title("Top Positive-Associated Words (Log2-Odds)")
    axes[1].set_xlabel("Positive Log2-Odds Ratio")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig03_imdb_top_discriminative_words.png", dpi=200)
    plt.close()

    stats = {
        "n_total": int(len(df)),
        "n_train_pool": int(len(train_df)),
        "n_test": int(len(test_df)),
        "train_pos_ratio": float(train_df["label"].mean()),
        "test_pos_ratio": float(test_df["label"].mean()),
        "missing_values": int(df["review"].isna().sum()),
        "html_tag_reviews_pct": float(df["review"].str.contains("<br", case=False, na=False).mean() * 100),
        "train_len_mean": float(np.mean(train_lens)),
        "train_len_median": float(np.median(train_lens)),
        "train_len_p90": float(np.percentile(train_lens, 90)),
        "train_len_p95": float(np.percentile(train_lens, 95)),
        "train_len_max": int(np.max(train_lens)),
        "pct_reviews_le_200": float(np.mean(np.array(train_lens) <= 200) * 100),
        "raw_unique_words_train": int(len(counts)),
        "total_tokens_train": int(total_tokens),
        "vocab_coverage_by_cutoff": cov_table,
        "top_pos_words": [[w, round(float(v), 3)] for w, v in top_pos[:8]],
        "top_neg_words": [[w, round(float(v), 3)] for w, v in top_neg[:8]],
    }
    (res_dir / "01_eda_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("EDA complete. Key stats:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
