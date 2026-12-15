"""Transfer Learning & LoRA experiments on IMDb Sentiment Analysis.

Builds directly on MLLB_03_LoRA_BERT_IMDb_PyTorch.ipynb and completes its
comparison table and "Questions to bring back to class":
  1. Frozen pretrained backbone + Logistic Regression (feature extraction)
  2. Full Fine-Tuning (all backbone + head weights updated, lr=2e-5)
  3. LoRA Fine-Tuning with validation-selected rank r in {1, 4, 8, 16} (alpha = 2*r)
  4. Learning-rate ablation for LoRA (lr=2e-5 vs lr=5e-4)
  5. By-hand algebraic verification of h = W_0 x + (alpha/r) B A x via torch.allclose
  6. Adapter disk footprint, reload check, and merge_and_unload() verification

Supports both `distilbert-base-uncased` (fits cleanly in 2 GB VRAM) and
`google-bert/bert-base-uncased` (e.g., on Google Colab T4).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from src.data_imdb import load_or_preprocess_imdb
from src.train_eval import set_seed


def get_lora_target_modules(checkpoint: str) -> List[str]:
    if "distilbert" in checkpoint.lower():
        return ["q_lin", "v_lin"]
    return ["query", "value"]


def prepare_hf_imdb_splits(
    checkpoint: str = "distilbert-base-uncased",
    data_dir: str | Path = "data",
    n_train: int = 2000,
    n_val: int = 500,
    n_test: int = 1000,
    max_len: int = 192,
    seed: int = 42,
) -> Dict:
    """Create balanced, leakage-free train/val/test subsets from the same IMDb corpus."""
    df = load_or_preprocess_imdb(data_dir)
    # Use the raw reviews (HTML stripped lightly) since BERT/DistilBERT WordPiece handles punctuation/case
    train_pool = df.iloc[:35_000].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_pool = df.iloc[35_000:].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    train_df = train_pool.iloc[:n_train]
    val_df = train_pool.iloc[n_train : n_train + n_val]
    test_df = test_pool.iloc[:n_test]

    tokenizer = AutoTokenizer.from_pretrained(checkpoint)

    def encode_df(sub_df) -> TensorDataset:
        texts = sub_df["clean_review"].tolist()
        enc = tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        labels = torch.tensor(sub_df["label"].to_numpy(dtype=np.int64), dtype=torch.long)
        return TensorDataset(enc["input_ids"], enc["attention_mask"], labels)

    return {
        "train_ds": encode_df(train_df),
        "val_ds": encode_df(val_df),
        "test_ds": encode_df(test_df),
        "tokenizer": tokenizer,
        "checkpoint": checkpoint,
        "max_len": max_len,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": n_test,
    }


@torch.no_grad()
def extract_cls_features(
    checkpoint: str,
    dataset: TensorDataset,
    device: torch.device,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract frozen [CLS] embeddings from a pretrained transformer backbone."""
    backbone = AutoModel.from_pretrained(checkpoint).to(device)
    backbone.eval()
    feats, labels = [], []
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    for ids, mask, y in loader:
        ids, mask = ids.to(device), mask.to(device)
        out = backbone(input_ids=ids, attention_mask=mask)
        cls_vec = out.last_hidden_state[:, 0, :].cpu().numpy()
        feats.append(cls_vec)
        labels.append(y.numpy())
    del backbone
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.vstack(feats), np.concatenate(labels)


def run_frozen_feature_extraction(splits: Dict, device: torch.device) -> Dict:
    """Strategy 1: Frozen pretrained backbone + Logistic Regression head (769 trainable params)."""
    t0 = time.time()
    X_tr, y_tr = extract_cls_features(splits["checkpoint"], splits["train_ds"], device)
    X_va, y_va = extract_cls_features(splits["checkpoint"], splits["val_ds"], device)
    X_te, y_te = extract_cls_features(splits["checkpoint"], splits["test_ds"], device)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(X_tr, y_tr)
    elapsed = time.time() - t0

    va_preds = clf.predict(X_va)
    te_probs = clf.predict_proba(X_te)[:, 1]
    te_preds = (te_probs > 0.5).astype(int)

    trainable_params = clf.coef_.size + clf.intercept_.size
    res = {
        "approach": "Frozen Backbone + Logistic Regression",
        "trainable_params": int(trainable_params),
        "val_acc": float(accuracy_score(y_va, va_preds)),
        "test_acc": float(accuracy_score(y_te, te_preds)),
        "test_f1": float(f1_score(y_te, te_preds)),
        "test_auc": float(roc_auc_score(y_te, te_probs)),
        "train_time_sec": float(elapsed),
    }
    print(
        f"[Frozen+LogReg] val_acc={res['val_acc']:.4f} | test_acc={res['test_acc']:.4f} | "
        f"params={trainable_params:,} | {elapsed:.1f}s"
    )
    return res


@torch.no_grad()
def evaluate_hf_model(
    model: torch.nn.Module,
    dataset: TensorDataset,
    device: torch.device,
    batch_size: int = 32,
) -> Dict:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_probs, all_y = [], []
    for ids, mask, y in loader:
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        all_probs.append(probs)
        all_y.append(y.numpy())
    probs = np.concatenate(all_probs)
    y_true = np.concatenate(all_y)
    preds = (probs > 0.5).astype(int)
    return {
        "acc": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds)),
        "auc": float(roc_auc_score(y_true, probs)),
        "probs": probs,
        "y_true": y_true,
    }


def train_hf_model(
    model: torch.nn.Module,
    train_ds: TensorDataset,
    val_ds: TensorDataset,
    device: torch.device,
    lr: float,
    epochs: int = 2,
    batch_size: int = 16,
    grad_accum: int = 1,
) -> Tuple[torch.nn.Module, List[float], float, float]:
    """Train a HuggingFace sequence classifier with optional fp16 mixed precision on CUDA."""
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    # Only enable fp16 AMP on GPUs with Tensor Cores (Compute Capability >= 7.0);
    # Pascal GPUs like MX250 (sm_61) execute fp16 slower than fp32.
    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 7
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_losses = []
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()
        for step, (ids, mask, y) in enumerate(loader, 1):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(input_ids=ids, attention_mask=mask, labels=y)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            total_loss += out.loss.item()

            if step % grad_accum == 0 or step == len(loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        avg_loss = total_loss / len(loader)
        epoch_losses.append(float(avg_loss))
        print(f"  epoch {epoch}/{epochs} | train_loss={avg_loss:.4f}")

    elapsed = time.time() - t0
    val_metrics = evaluate_hf_model(model, val_ds, device)
    return model, epoch_losses, val_metrics["acc"], elapsed


def run_full_finetuning(
    splits: Dict,
    device: torch.device,
    lr: float = 2e-5,
    epochs: int = 2,
    batch_size: int = 8,
    seed: int = 42,
) -> Dict:
    """Strategy 2: Full fine-tuning of all backbone + classification head parameters."""
    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        splits["checkpoint"], num_labels=2
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"[Full Fine-Tuning] lr={lr} | trainable={trainable_params:,}")
    model, losses, val_acc, elapsed = train_hf_model(
        model, splits["train_ds"], splits["val_ds"], device, lr=lr, epochs=epochs, batch_size=batch_size
    )
    te = evaluate_hf_model(model, splits["test_ds"], device)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "approach": f"Full Fine-Tuning (lr={lr})",
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": float(100.0 * trainable_params / total_params),
        "val_acc": float(val_acc),
        "test_acc": float(te["acc"]),
        "test_f1": float(te["f1"]),
        "test_auc": float(te["auc"]),
        "train_losses": losses,
        "train_time_sec": float(elapsed),
    }
    print(
        f"==> [Full FT] val_acc={val_acc:.4f} | test_acc={te['acc']:.4f} | {elapsed:.1f}s"
    )
    return res


def verify_lora_math_and_merge(
    lora_model: PeftModel,
    checkpoint: str,
    test_ds: TensorDataset,
    device: torch.device,
) -> Dict:
    """Verify h = W_0 x + (alpha/r) B A x by hand, save/reload adapter, and merge_and_unload."""
    lora_model.eval()
    if "distilbert" in checkpoint.lower():
        q = lora_model.base_model.model.distilbert.transformer.layer[0].attention.q_lin
    else:
        q = lora_model.base_model.model.bert.encoder.layer[0].attention.self.query

    A = q.lora_A["default"].weight  # (r, d)
    B = q.lora_B["default"].weight  # (d, r)
    s = q.scaling["default"]  # alpha / r
    x = torch.randn(4, A.shape[1], device=device)
    with torch.no_grad():
        manual = q.base_layer(x) + (x @ A.T) @ B.T * s
        peft_out = q(x)
        math_match = bool(torch.allclose(manual, peft_out, atol=1e-5))
        max_diff = float((manual - peft_out).abs().max().item())

    acc_before = evaluate_hf_model(lora_model, test_ds, device)["acc"]
    with tempfile.TemporaryDirectory() as tmpdir:
        lora_model.save_pretrained(tmpdir)
        adapter_file = Path(tmpdir) / "adapter_model.safetensors"
        adapter_mb = adapter_file.stat().st_size / 1e6

        base = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
        reloaded = PeftModel.from_pretrained(base, tmpdir).to(device)
        acc_reloaded = evaluate_hf_model(reloaded, test_ds, device)["acc"]

        merged = reloaded.merge_and_unload()
        acc_merged = evaluate_hf_model(merged, test_ds, device)["acc"]
        merged_params = int(merged.num_parameters())
        del reloaded, merged, base
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "manual_formula_allclose": math_match,
        "manual_max_abs_diff": max_diff,
        "adapter_size_mb": float(adapter_mb),
        "acc_before_save": float(acc_before),
        "acc_reloaded": float(acc_reloaded),
        "acc_merged": float(acc_merged),
        "merged_total_params": merged_params,
    }


def run_lora_experiment(
    splits: Dict,
    device: torch.device,
    r: int = 8,
    lr: float = 5e-4,
    epochs: int = 2,
    batch_size: int = 8,
    seed: int = 42,
    verify_adapter: bool = False,
) -> Dict:
    """Strategy 3: LoRA fine-tuning with alpha = 2*r on query and value projections."""
    set_seed(seed)
    alpha = 2 * r
    base_model = AutoModelForSequenceClassification.from_pretrained(
        splits["checkpoint"], num_labels=2
    )
    target_modules = get_lora_target_modules(splits["checkpoint"])
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=alpha,
        lora_dropout=0.1,
        target_modules=target_modules,
    )
    lora_model = get_peft_model(base_model, config).to(device)
    total_params = sum(p.numel() for p in lora_model.parameters())
    trainable_params = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)

    print(
        f"[LoRA r={r}, alpha={alpha}, lr={lr}] "
        f"trainable={trainable_params:,} ({100*trainable_params/total_params:.3f}%)"
    )
    lora_model, losses, val_acc, elapsed = train_hf_model(
        lora_model,
        splits["train_ds"],
        splits["val_ds"],
        device,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
    )
    te = evaluate_hf_model(lora_model, splits["test_ds"], device)

    verification = None
    if verify_adapter:
        verification = verify_lora_math_and_merge(
            lora_model, splits["checkpoint"], splits["test_ds"], device
        )

    del lora_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    res = {
        "approach": f"LoRA (r={r}, lr={lr})",
        "r": r,
        "alpha": alpha,
        "lr": lr,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "trainable_pct": float(100.0 * trainable_params / total_params),
        "val_acc": float(val_acc),
        "test_acc": float(te["acc"]),
        "test_f1": float(te["f1"]),
        "test_auc": float(te["auc"]),
        "train_losses": losses,
        "train_time_sec": float(elapsed),
        "verification": verification,
    }
    print(
        f"==> [LoRA r={r}, lr={lr}] val_acc={val_acc:.4f} | test_acc={te['acc']:.4f} | {elapsed:.1f}s"
    )
    return res
