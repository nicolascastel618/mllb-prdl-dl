# Oral Defense Study Guide — PRDL & MLLB Deep Learning Project

**Student:** Nicolas Castel  
**Purpose:** Quick 5-minute revision sheet so you can confidently explain **every architectural decision, formula, hyperparameter, ablation result, and code line** during your class oral defense.

---

## 1. The 30-Second Pitch (How the Whole Project Fits Together)

> *"Instead of chasing a black-box SOTA model, I built a unified, reproducible PyTorch repository addressing all three required DL areas on a 2 GB laptop GPU: (1) an apples-to-apples benchmark and 7 ablations of Dense, 1D-CNN, LSTM, GRU+Masked Attention, and a PyTorch Transformer on IMDb 50k; (2) Transfer Learning and LoRA on `bert-small` in a low-label regime (1,500 reviews), answering all 4 class questions from `MLLB_03`; and (3) Autoregressive Generative AI comparing `CharLSTM` vs. a causal `CharMiniGPT` on *Alice in Wonderland* with Greedy, Temperature, and Top-$k$ decoding."*

---

## 2. Likely Professor Questions & Crisp Answers

### Data & Preprocessing (`src/data_imdb.py`)
1. **Why did you cap the vocabulary at `MAX_VOCAB = 20,000` instead of keeping all ~175k words like the class CNN notebook?**
   - By Zipf's Law, the top 20,000 words cover **97.59%** of all 8.24M training tokens (Figure 2), while shrinking the embedding table by ~89% (from 52.8M params down to 1.28M), preventing instant overfitting and keeping all 5 models comparable at ~1.3M total params.
2. **How did you prevent data leakage?**
   - First split 35k train / 15k test (same as class), then split 35k into 31,500 train / 3,500 val (seed 42). The vocabulary `Counter` is fitted **only on the 31,500 training reviews**, checkpoints are selected **only by validation loss**, and the 15,000 test reviews are evaluated once at the end.
3. **Why did your EDA show `"redeeming"` as a top negative word?**
   - Reviewers write *"no redeeming qualities"* or *"no redeeming value."* That proves why unigram bag-of-words misses negation and motivates context-aware sequence models.

### Core Architectures & Ablations (`src/models_clf.py`, `src/train_eval.py`)
4. **Why does `TextCNN` call `.permute(0, 2, 1)` right after `nn.Embedding`?**
   - `nn.Embedding` outputs `(B, T, E)` (batch, time, channels), whereas PyTorch `nn.Conv1d` slides filters along the **last** axis and requires `(B, E, T)`.
5. **Why did `LSTM (Post-Padded, Unmasked)` crash by -12.20% (`86.26%` -> `74.06%`)?**
   - Because `SentimentLSTM` reads only the **last hidden state** `h_n[-1]`. With post-padding and no `pack_padded_sequence`, short reviews feed 100+ trailing `<PAD>` zeros *after* the real words, washing out the LSTM's memory before classification. Pre-padding feeds zeros first and real words last.
6. **Explain your `AdditiveAttention` equations and why masking matters even when accuracy only changed from `88.35%` to `88.00%`.**
   - Equations: $u_t = v^\top \tanh(W h_t)$, masked with `-1e9` on padding positions, $\alpha = \text{softmax}(u, \text{dim}=1)$, context $c = \sum_t \alpha_t h_t$. Without the mask, short reviews ($\le 60$ words) leaked **38.82% of total attention mass** onto meaningless `<PAD>` tokens (Figure 7), breaking interpretability.
7. **Why did `Dense (MeanPool MLP)` get `87.61%` and `Attention-Only (No GRU)` get `86.81%`, beating a scratch Transformer (`85.45%`)?**
   - IMDb document sentiment is heavily lexical (many strong sentiment adjectives per review). A scratch Transformer has $O(T^2)$ self-attention with weaker inductive bias than CNN/RNN and took 4.6× longer (215s vs 46s), overfitting by epoch 3 on 31.5k reviews—which directly motivates pretrained Transformers in Area 2.
8. **Why did `Post-LN` (`86.89%`) beat `Pre-LN` (`85.45%`) in your Transformer ablation?**
   - Pre-LN's main benefit is stabilizing gradients across *deep* Transformer stacks ($L \ge 6$). In a shallow 1-layer scratch encoder, gradients already reach embeddings easily, and Post-LN normalizes the residual output right before mean pooling.
9. **Why `BCEWithLogitsLoss` instead of `Sigmoid` + `BCELoss`?**
   - Combining sigmoid + cross-entropy inside `BCEWithLogitsLoss` uses the log-sum-exp trick for numerical stability (avoiding $\log(0)$).

### Transfer Learning & LoRA (`src/lora_transfer.py`)
10. **What is LoRA mathematically, and why initialize $B = 0$ (and $A$ random)?**
    - Freeze $W_0 \in \mathbb{R}^{d \times k}$ and compute $h = W_0 x + \frac{\alpha}{r} B A x$ where $A \in \mathbb{R}^{r \times k}, B \in \mathbb{R}^{d \times r}$ has rank $\le r$. Setting $B=0, A \neq 0$ ensures $\Delta W = 0$ at step 0 (starts at exact pretrained BERT) while breaking symmetry so gradients flow into $B$ immediately.
11. **Why did LoRA (`r=8`) crash to `57.63%` when trained with Full Fine-Tuning's `lr=2e-5`, vs. `81.25%` at `lr=5e-4`?**
    - Full FT updates all 28.76M weights together with tiny steps to avoid catastrophic forgetting. LoRA updates only 0.23% of weights starting from $B=0$, so `2e-5` barely moves the adapters in 3 epochs; `5e-4` (10–25× larger) adapts the low-rank subspace safely while $W_0$ stays frozen.
12. **Why did you check `torch.allclose` on the *trained* model instead of before training?**
    - Before training, $B = 0$, so `q.base_layer(x) + 0` would trivially match even if the $BA$ formula or transpose `(x @ A.T) @ B.T` were wrong! After training, $B \neq 0$, and our check matched PEFT with `max_abs_diff = 0.0`.
13. **What does `merge_and_unload()` do?**
    - Computes $W_{\text{merged}} = W_0 + \frac{\alpha}{r}BA$ once permanently, yielding a standard 28.76M-param BERT with **zero extra inference latency** (verified identical `81.25%` accuracy; adapter disk size before merging was just **0.27 MB** vs ~115 MB full model).
14. **How do Self-Supervised Learning, Contrastive Learning (CLIP), Zero-Shot, In-Context Learning, and Generative Models connect?**
    - **SSL** (MLM / Causal LM) pretrains foundation models without labels. **Contrastive Learning** (CLIP) aligns image and text embeddings via InfoNCE, enabling **Zero-Shot** classification via text prompts. **In-Context Learning** adapts large autoregressive LLMs via prompt examples with zero gradient updates. **Generative Models** minimize $D_{\text{KL}}(P_{\text{data}} \| P_{\text{model}})$, which equals Maximum Likelihood / Cross-Entropy.

### Generative AI (`src/gen_text.py`)
15. **What were the two key missing pieces in `TODO_Notebook_04_Simple_Transformer.ipynb` that you added to build `CharMiniGPT`?**
    - (1) **Learned positional embeddings** (otherwise self-attention is order-blind), and (2) a **lower-triangular causal mask** registered via `self.register_buffer("causal_mask", torch.tril(...))` so position $t$ cannot attend to future characters $j > t$ during parallel training.
16. **Why use `register_buffer` for the causal mask?**
    - So `.to("cuda")` moves the mask onto GPU and `state_dict()` tracks it, while keeping `requires_grad=False` so the optimizer does not update it.
17. **What did your chronological 90/10 validation split reveal about `CharLSTM` vs. `CharMiniGPT`?**
    - `CharLSTM` (310k params) hit best validation perplexity **4.49** at epoch 3 then severely memorized/overfit (train loss fell to 0.755 while val PPL degraded to 6.49). `CharMiniGPT` (165k params, 47% smaller!) generalized smoothly to **4.39** val PPL at epoch 12 with zero overfitting.
18. **How do Greedy, Temperature ($T$), and Top-$k$ differ on raw logits $z$?**
    - **Greedy:** $\arg\max z$ -> deterministic repetition loops (`7.8%` unique 4-grams).
    - **Temperature:** $\text{softmax}(z / T)$ -> $T < 1$ sharpens (safer/repetitive), $T > 1$ flattens (creative -> gibberish at $T=1.3$, `64.4%` valid words).
    - **Top-$k$:** Keeps only the $k$ largest logits (`-inf` for the rest) before softmax, cutting the noisy tail (`k=5, T=0.8` -> `98.0%` valid words + `81.3%` unique 4-grams).

### Real AI Error Bounties (Know Your 3 Stories!)
19. **What real errors did you catch and fix?**
    - **Pascal MX250 FP16 trap:** Blind `torch.amp.autocast("cuda")` was **25.7% slower** (`2.69s` vs `2.14s`) on MX250 (`sm_61`, no Tensor Cores) -> gated AMP to `compute_capability >= 7`.
    - **`uv` silent CUDA->CPU overwrite & `transformers 5.x` mismatch:** Second `uv pip install` replaced `torch==2.5.1+cu124` with CPU `torch==2.15.0` -> caught via explicit GPU kernel test & pinned `transformers==4.49.0, peft==0.14.0`.
    - **Hardcoded Figure 9 title (`2 Epochs` -> `3 Epochs`):** Caught by visually inspecting the PNG against `03_transfer_lora_results.json` -> parameterized with `f"({args.epochs} Epochs)"`.
