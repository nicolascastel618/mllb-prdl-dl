"""Shared PyTorch training, validation, and evaluation utilities."""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        try:
            # Verify GPU kernel execution works on this CUDA architecture
            x = torch.zeros(1, device="cuda")
            _ = (x + 1).item()
            return torch.device("cuda")
        except Exception as exc:
            print(f"[Warning] CUDA detected but kernel test failed ({exc}); falling back to CPU.")
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Tuple[float, float]:
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        logits = model(xb).squeeze(1)
        loss = criterion(logits, yb)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = yb.size(0)
        total_loss += loss.item() * bs
        preds = (torch.sigmoid(logits) > 0.5).float()
        correct += (preds == yb).sum().item()
        n += bs
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_probs, all_targets = [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb).squeeze(1)
        loss = criterion(logits, yb)
        probs = torch.sigmoid(logits)

        bs = yb.size(0)
        total_loss += loss.item() * bs
        correct += ((probs > 0.5).float() == yb).sum().item()
        n += bs
        all_probs.append(probs.cpu().numpy())
        all_targets.append(yb.cpu().numpy())
    return (
        total_loss / n,
        correct / n,
        np.concatenate(all_probs),
        np.concatenate(all_targets),
    )


def fit_and_evaluate(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 6,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
) -> Dict:
    """Train model, keep best validation-loss checkpoint, evaluate once on test set."""
    model = model.to(device)
    total_params, trainable_params = count_parameters(model)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_val_acc = va_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"[{name}] epoch {epoch}/{epochs} | "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )

    train_time = time.time() - t0
    model.load_state_dict(best_state)

    test_loss, test_acc, test_probs, test_y = evaluate_loader(
        model, test_loader, criterion, device
    )
    test_preds = (test_probs > 0.5).astype(int)
    test_y_int = test_y.astype(int)
    fpr, tpr, _ = roc_curve(test_y_int, test_probs)

    metrics = {
        "name": name,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "best_val_acc": float(best_val_acc),
        "test_loss": float(test_loss),
        "test_acc": float(accuracy_score(test_y_int, test_preds)),
        "test_precision": float(precision_score(test_y_int, test_preds)),
        "test_recall": float(recall_score(test_y_int, test_preds)),
        "test_f1": float(f1_score(test_y_int, test_preds)),
        "test_auc": float(roc_auc_score(test_y_int, test_probs)),
        "confusion_matrix": confusion_matrix(test_y_int, test_preds).tolist(),
        "train_time_sec": float(train_time),
        "history": history,
    }
    print(
        f"==> [{name}] DONE in {train_time:.1f}s | best_ep={best_epoch} | "
        f"test_acc={metrics['test_acc']*100:.2f}% | F1={metrics['test_f1']:.4f} | "
        f"AUC={metrics['test_auc']:.4f} | params={trainable_params:,}"
    )
    return {
        "metrics": metrics,
        "model": model,
        "test_probs": test_probs,
        "test_y": test_y_int,
        "roc": (fpr, tpr),
    }
