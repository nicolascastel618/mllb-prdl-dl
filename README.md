# PRDL & MLLB — Deep Learning Project

**Author:** Nicolas Castel  
**Institution:** ETSIT — Universidad Politécnica de Madrid (UPM)  
**Courses:** Predictive and Descriptive Learning (PRDL) & Machine Learning Lab (MLLB)

## Overview

This repository contains the complete, reproducible PyTorch codebase, Jupyter notebooks, experimental outputs, figures, and LaTeX source reports (`PRDL_DL.tex` and `MLLB_DL.tex`) for the Deep Learning project.

Following the course guidelines, the project explicitly addresses three core pillars through focused, interpretable experiments rather than unexplainable black-box scale:

1. **Core Deep Learning Architectures & Mandatory Ablation Studies** *(IMDb 50k Movie Reviews)*
   - Unified leakage-free data pipeline (31,500 train / 3,500 val / 15,000 test; vocabulary capped at 20,000 tokens).
   - Progressive comparison: **Dense Mean-Pool MLP** -> **Multi-Kernel 1D-CNN** -> **LSTM** -> **GRU + Masked Additive Attention** -> **PyTorch Transformer Encoder**.
   - Systematic ablations: CNN kernel scales & Dropout ($0.0, 0.3, 0.5$), LSTM pre- vs. post-padding & BiLSTM, Attention presence / padding-mask leakage / Weighted-BoW without GRU, and Transformer Pre-LN vs. Post-LN & Positional Embeddings.
2. **Learning Strategies & Parameter-Efficient Fine-Tuning** *(IMDb Sentiment Transfer)*
   - Direct comparison of **Frozen Pretrained Backbone + Logistic Regression**, **Full Fine-Tuning**, and **LoRA** ($r \in \{1, 4, 8, 16\}$ selected on validation + learning-rate ablation `2e-5` vs `5e-4`).
   - Exact algebraic verification of $h = W_0 x + \frac{\alpha}{r} B A x$, adapter footprint measurement, reload check, and `merge_and_unload()` verification.
3. **Basic Generative AI — Autoregressive Language Modeling** *(*Alice's Adventures in Wonderland*)*
   - Self-supervised character-level next-token prediction comparing **CharLSTM** and **CharMiniGPT** (causal Transformer with positional embeddings and lower-triangular look-ahead mask).
   - Analysis of **Greedy**, **Temperature** ($T \in \{0.2, 0.5, 0.8, 1.0, 1.3\}$), and **Top-$k$** ($k \in \{1, 5, 10\}$) decoding via probability distributions, perplexity, diversity, and qualitative text samples.

## Repository Structure

```text
mllb-prdl-dl/
├── src/
│   ├── data_imdb.py          # Unified IMDb downloading, cleaning, vocab & DataLoaders
│   ├── models_clf.py         # Dense, 1D-CNN, LSTM, GRU+Attention, PyTorch Transformer
│   ├── train_eval.py         # Shared training loop, best-val checkpointing & metrics
│   ├── lora_transfer.py      # Frozen, Full Fine-Tuning & LoRA experiments
│   └── gen_text.py           # CharLSTM, CharMiniGPT & sampling strategies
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
├── results/                  # Structured JSON metrics from all runs
├── figures/                  # Publication-ready PNG figures used in the reports
├── reports/
│   ├── PRDL_DL.tex           # Theoretical & analytical report (Overleaf-ready LaTeX)
│   ├── MLLB_DL.tex           # Practical & engineering report (Overleaf-ready LaTeX)
│   └── ORAL_DEFENSE_GUIDE.md # Concise study sheet for oral defense
├── requirements.txt
└── README.md
```

## Quick Start

```bash
python -m venv .venv
# Activate virtual environment, then install dependencies:
pip install -r requirements.txt

# Run all four experimental stages end-to-end:
python scripts/run_01_eda.py
python scripts/run_02_core_models.py
python scripts/run_03_transfer_lora.py
python scripts/run_04_generative.py
```

*(Note: `data/` and saved checkpoints `*.pt` are excluded via `.gitignore`; scripts automatically download the public IMDb and Project Gutenberg datasets on first run.)*
