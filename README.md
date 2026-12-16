# PRDL & MLLB — Deep Learning Project

**Author:** Nicolas Castel  
**Institution:** ETSIT — Universidad Politécnica de Madrid (UPM)  
**Courses:** Predictive and Descriptive Learning (PRDL) & Machine Learning Lab (MLLB)

## Overview

This repository contains the complete, reproducible PyTorch codebase, executed CLI experiments, structured Jupyter notebooks, 12 publication-ready figures, and Overleaf-ready LaTeX reports ([`reports/PRDL_DL.tex`](reports/PRDL_DL.tex) and [`reports/MLLB_DL.tex`](reports/MLLB_DL.tex)) for the Deep Learning project.

Following the course guidelines, the project explicitly addresses all three mandatory areas through controlled, interpretable experiments runnable on a 2 GB laptop GPU (NVIDIA GeForce MX250, with full Google Colab compatibility):

1. **Core Architectures & Mandatory Ablations** *(IMDb 50k Movie Reviews)* — Unified leakage-free split (31,500 train / 3,500 val / 15,000 test; `MAX_VOCAB=20,000` covering 97.59% of tokens; `MAX_LEN=200`).
2. **Learning Strategies & Parameter-Efficient Transfer Learning** *(IMDb Low-Label Regime: 1,500 train / 300 val / 800 test)* — Frozen Backbone + Logistic Regression vs. Full Fine-Tuning vs. LoRA ($r \in \{1, 4, 8, 16\}$ + LR ablation + manual algebraic & merge verification).
3. **Basic Generative AI** *(*Alice's Adventures in Wonderland*, 144,430 chars, 45-char vocab, 90/10 chronological split)* — Autoregressive `CharLSTM` vs. causal `CharMiniGPT` + Greedy, Temperature, and Top-$k$ decoding analysis.

---

## Headline Experimental Results

### Area 1 — Core Architectures & Key Ablations (15,000 IMDb Test Reviews)

| Model / Ablation | Trainable Params | Best Epoch | Test Acc | Test F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **GRU + Masked Attention** *(best core)* | 1,307,137 | 4 | **88.35%** | **0.8844** | **0.9516** |
| Dense (MeanPool MLP) | 1,284,225 | 4 | 87.61% | 0.8763 | 0.9472 |
| LSTM (Pre-Padded) | 1,313,345 | 5 | 86.26% | 0.8534 | 0.9416 |
| Transformer (Pre-LN, 1L from scratch) | 1,326,209 | 3 | 85.45% | 0.8549 | 0.9307 |
| 1D-CNN (Multi-Kernel `[3,4,5]`, Drop=0.3) | 1,317,153 | 5 | 85.31% | 0.8554 | 0.9309 |
| *Ablation:* LSTM (Post-Padded, unmasked) | 1,313,345 | 5 | **74.06%** | 0.7165 | 0.7808 |
| *Ablation:* GRU + Unmasked Attention *(38.82% pad mass)* | 1,307,137 | 4 | 88.00% | 0.8762 | 0.9543 |
| *Ablation:* GRU Last-State (no attention) | 1,305,025 | 4 | 87.36% | 0.8816 | 0.9550 |
| *Ablation:* Attention-Only (no GRU / Weighted BoW) | 1,282,177 | 5 | 86.81% | 0.8649 | 0.9421 |
| *Ablation:* CNN (Dropout=0.0 — 96.9% train overfit) | 1,317,153 | 4 | 86.08% | 0.8633 | 0.9357 |
| *Ablation:* Transformer (Post-LN) | 1,326,081 | 5 | 86.89% | 0.8739 | 0.9427 |
| *Ablation:* Transformer (No Positional Emb.) | 1,313,409 | 4 | 86.59% | 0.8665 | 0.9400 |

### Area 2 — Transfer Learning & LoRA (`prajjwal1/bert-small`, 1,500 Train / 300 Val / 800 Test)

| Strategy | Trainable Params (%) | Val Acc | Test Acc | ROC-AUC |
|---|---:|---:|---:|---:|
| Frozen Backbone + Logistic Regression | 513 (0.002%) | 72.00% | 72.62% | 0.8072 |
| Full Fine-Tuning (`lr=2e-5`) | 28,764,674 (100.0%) | 81.00% | 82.13% | 0.9017 |
| LoRA (`r=1`, `lr=5e-4`) | 9,218 (0.032%) | 80.00% | 80.87% | 0.8876 |
| LoRA (`r=4`, val-selected, `lr=5e-4`) | 33,794 (0.117%) | **81.00%** | 80.75% | 0.8971 |
| LoRA (`r=8`, `lr=5e-4`; 0.27 MB adapter; diff=0.0) | 66,562 (0.231%) | 80.67% | 81.25% | 0.8941 |
| **LoRA (`r=16`, `lr=5e-4`)** | 132,098 (0.457%) | 80.33% | **82.37%** | 0.8986 |
| *Ablation:* LoRA (`r=8`, `lr=2e-5`) | 66,562 (0.231%) | 51.00% | **57.63%** | 0.6110 |

### Area 3 — Autoregressive Generative AI (*Alice in Wonderland*)

| Model | Trainable Params | Best Val Loss | Best Val Perplexity | Optimal Sampling Highlight |
|---|---:|---:|---:|---|
| `CharLSTM` | 309,965 | 1.5018 (ep. 3) | 4.49 *(overfits to 6.49)* | $T=0.5$: 78.6% uniq. 4g, 96.3% valid words |
| **`CharMiniGPT` (Causal)** | **165,357** | **1.4794 (ep. 12)** | **4.39** *(zero overfit)* | **$T=0.5$: 84.0% uniq. 4g, 100.0% valid words** |

---

## Repository Structure

```text
mllb-prdl-dl/
├── src/
│   ├── data_imdb.py          # Unified IMDb download, cleaning, 20k vocab & DataLoaders
│   ├── models_clf.py         # Dense, 1D-CNN, LSTM, GRU+Attention, PyTorch Transformer
│   ├── train_eval.py         # Shared training loop, best-val checkpointing & metrics
│   ├── lora_transfer.py      # Frozen, Full Fine-Tuning, LoRA, manual check & merge
│   └── gen_text.py           # CharLSTM, CharMiniGPT (causal mask) & decoding samplers
├── scripts/
│   ├── run_01_eda.py
│   ├── run_02_core_models.py
│   ├── run_03_transfer_lora.py
│   └── run_04_generative.py
├── notebooks/
│   ├── 01_eda_imdb.ipynb
│   ├── 02_core_architectures_and_ablations.ipynb
│   ├── 03_transfer_learning_lora_imdb.ipynb
│   └── 04_generative_ai_char_lm.ipynb
├── results/                  # Exact JSON metrics from every run
├── figures/                  # 12 publication-ready PNG figures
├── reports/
│   ├── PRDL_DL.tex           # Overleaf-ready theoretical & analytical report
│   ├── MLLB_DL.tex           # Overleaf-ready engineering & implementation report
│   └── ORAL_DEFENSE_GUIDE.md # Concise Q&A sheet for oral presentation
├── requirements.txt
└── README.md
```

## Reproducing All Experiments

```bash
python -m venv .venv
pip install -r requirements.txt

python scripts/run_01_eda.py
python scripts/run_02_core_models.py
python scripts/run_03_transfer_lora.py          # pass --checkpoint google-bert/bert-base-uncased on Colab T4
python scripts/run_04_generative.py
```

## Compiling the LaTeX Reports on Overleaf

Upload `reports/PRDL_DL.tex` (or `reports/MLLB_DL.tex`) together with the `figures/` folder into an Overleaf project. Both `.tex` files declare `\graphicspath{{../figures/}{figures/}}`, so all figures resolve automatically both locally and in Overleaf without modifying any paths.
