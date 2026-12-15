"""Experiment 03: Transfer Learning & Parameter-Efficient Fine-Tuning (LoRA) on IMDb.

Completes the comparison table and "Questions to bring back to class" from
MLLB_03_LoRA_BERT_IMDb_PyTorch.ipynb using `distilbert-base-uncased` (66M params,
same 768 hidden dim as BERT-base, fits cleanly inside 2 GB VRAM — pass
`--checkpoint google-bert/bert-base-uncased` on Google Colab T4 for BERT-base):

  1. Frozen Backbone + Logistic Regression (769 trainable params)
  2. Full Fine-Tuning (all 66.95M params, lr=2e-5)
  3. LoRA Rank Ablation: r in {1, 4, 8, 16} (alpha = 2*r, lr=5e-4) selected on VALIDATION
  4. LoRA Learning-Rate Ablation: r=8 at lr=2e-5 vs lr=5e-4 (Question 2 of MLLB_03)
  5. By-hand matrix check (torch.allclose), adapter disk size, reload & merge_and_unload()

Produces:
  - results/03_transfer_lora_results.json
  - figures/fig08_transfer_learning_comparison.png
  - figures/fig09_lora_rank_and_lr_ablation.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.lora_transfer import (
    prepare_hf_imdb_splits,
    run_frozen_feature_extraction,
    run_full_finetuning,
    run_lora_experiment,
)
from src.train_eval import get_device, set_seed

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="prajjwal1/bert-small")
    parser.add_argument("--n_train", type=int, default=1500)
    parser.add_argument("--n_val", type=int, default=300)
    parser.add_argument("--n_test", type=int, default=800)
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    fig_dir = ROOT / "figures"
    res_dir = ROOT / "results"
    fig_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)

    set_seed(42)
    device = get_device()
    print(f"Running Experiment 03 ({args.checkpoint}) on device: {device}")

    splits = prepare_hf_imdb_splits(
        checkpoint=args.checkpoint,
        data_dir=ROOT / "data",
        n_train=args.n_train,
        n_val=args.n_val,
        n_test=args.n_test,
        max_len=args.max_len,
        seed=42,
    )

    # 1. Frozen feature extraction
    frozen_res = run_frozen_feature_extraction(splits, device)

    # 2. Full fine-tuning
    full_ft_res = run_full_finetuning(
        splits, device, lr=2e-5, epochs=args.epochs, batch_size=args.batch_size
    )

    # 3. LoRA rank ablation r in {1, 4, 8, 16} at lr=5e-4
    lora_ranks = {}
    for r in (1, 4, 8, 16):
        lora_ranks[str(r)] = run_lora_experiment(
            splits,
            device,
            r=r,
            lr=5e-4,
            epochs=args.epochs,
            batch_size=args.batch_size,
            verify_adapter=(r == 8),
        )

    # 4. LoRA learning rate ablation (Question 2 from MLLB_03: lr=2e-5 vs lr=5e-4)
    lora_lr_low = run_lora_experiment(
        splits,
        device,
        r=8,
        lr=2e-5,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verify_adapter=False,
    )

    best_r = max(lora_ranks, key=lambda k: lora_ranks[k]["val_acc"])
    best_lora = lora_ranks[best_r]

    # ---------------- FIGURES ----------------
    # Fig 8: 3-way Transfer Learning comparison (Accuracy vs Log Trainable Params)
    approaches = [
        ("Frozen +\nLogReg", frozen_res["test_acc"] * 100, frozen_res["trainable_params"], frozen_res["train_time_sec"]),
        (f"LoRA\n(best r={best_r})", best_lora["test_acc"] * 100, best_lora["trainable_params"], best_lora["train_time_sec"]),
        ("Full\nFine-Tuning", full_ft_res["test_acc"] * 100, full_ft_res["trainable_params"], full_ft_res["train_time_sec"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    names = [a[0] for a in approaches]
    accs = [a[1] for a in approaches]
    params = [a[2] for a in approaches]
    colors = ["#4C72B0", "#55A868", "#DD8452"]

    bars = axes[0].bar(names, accs, color=colors, edgecolor="black", alpha=0.88, width=0.55)
    axes[0].set_ylabel("IMDb Test Accuracy (%)")
    axes[0].set_title(f"Transfer Learning Strategies ({args.checkpoint})")
    axes[0].set_ylim(max(50, min(accs) - 8), min(100, max(accs) + 5))
    for bar, v in zip(bars, accs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.5, f"{v:.2f}%", ha="center", fontweight="bold")

    bars2 = axes[1].bar(names, params, color=colors, edgecolor="black", alpha=0.88, width=0.55)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Trainable Parameters (Log Scale)")
    axes[1].set_title("Parameter Efficiency: Frozen vs. LoRA vs. Full FT")
    for bar, p in zip(bars2, params):
        axes[1].text(bar.get_x() + bar.get_width() / 2, p * 1.3, f"{p:,}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(100, max(params) * 6)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig08_transfer_learning_comparison.png", dpi=200)
    plt.close()

    # Fig 9: LoRA Rank Ablation (Val vs Test) + LR Ablation
    ranks = [1, 4, 8, 16]
    val_accs = [lora_ranks[str(r)]["val_acc"] * 100 for r in ranks]
    test_accs = [lora_ranks[str(r)]["test_acc"] * 100 for r in ranks]
    r_params = [lora_ranks[str(r)]["trainable_params"] / 1e3 for r in ranks]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    axes[0].plot(ranks, val_accs, "o-", lw=2.0, color="#4C72B0", label="Validation Acc (%)")
    axes[0].plot(ranks, test_accs, "s--", lw=2.0, color="#55A868", label="Test Acc (%)")
    axes[0].set_xticks(ranks)
    axes[0].set_xticklabels([f"r={r}\n({p:.0f}k)" for r, p in zip(ranks, r_params)])
    axes[0].set_xlabel("LoRA Rank r (and Trainable Params)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("LoRA Rank Ablation (alpha = 2r, lr = 5e-4)")
    axes[0].legend()

    lr_labels = ["LoRA r=8\nlr = 2e-5\n(Full-FT LR)", "LoRA r=8\nlr = 5e-4\n(LoRA LR)"]
    lr_vals = [lora_lr_low["test_acc"] * 100, lora_ranks["8"]["test_acc"] * 100]
    bars_lr = axes[1].bar(lr_labels, lr_vals, color=["#C44E52", "#55A868"], edgecolor="black", width=0.48, alpha=0.88)
    axes[1].set_ylabel("IMDb Test Accuracy (%)")
    axes[1].set_title(f"LoRA Learning-Rate Ablation ({args.epochs} Epochs)")
    axes[1].set_ylim(max(45, min(lr_vals) - 10), min(100, max(lr_vals) + 6))
    for bar, v in zip(bars_lr, lr_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.2f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(fig_dir / "fig09_lora_rank_and_lr_ablation.png", dpi=200)
    plt.close()

    payload = {
        "device": str(device),
        "config": vars(args),
        "frozen_feature_extraction": frozen_res,
        "full_finetuning": full_ft_res,
        "lora_rank_ablation": lora_ranks,
        "best_lora_rank_by_val": int(best_r),
        "lora_lr_low_ablation": lora_lr_low,
    }
    (res_dir / "03_transfer_lora_results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print("\nSaved results/03_transfer_lora_results.json and figures 08-09.")


if __name__ == "__main__":
    main()
