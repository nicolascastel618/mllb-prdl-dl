"""Core Deep Learning architectures for IMDb Sentiment Analysis (PyTorch).

Covers the full architectural progression required by PRDL & MLLB:
  1. DenseEmbeddingBaseline  (Feed-Forward MLP on masked mean-pooled embeddings)
  2. TextCNN                 (Multi-scale or single-scale 1D-CNN + global max pooling)
  3. SentimentLSTM           (Unidirectional / Bidirectional LSTM)
  4. SentimentGRUAttention   (GRU + Masked Additive Bahdanau Attention, with ablation modes)
  5. TransformerClassifier   (Custom PyTorch Transformer Encoder: Pre-LN vs Post-LN,
                              with/without Positional Encoding, explicit padding mask)

All models output raw logits of shape (batch, 1) for use with nn.BCEWithLogitsLoss().
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseEmbeddingBaseline(nn.Module):
    """Feed-Forward baseline: masked mean pooling of word embeddings + MLP."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop1 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.drop2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1).float()  # (B, T, 1)
        emb = self.drop1(self.embedding(x)) * mask  # (B, T, E)
        lengths = mask.sum(dim=1).clamp(min=1.0)  # (B, 1)
        pooled = emb.sum(dim=1) / lengths  # (B, E)
        h = F.relu(self.fc1(pooled))
        return self.fc2(self.drop2(h))


class TextCNN(nn.Module):
    """1D-CNN for text classification (Kim, 2014 style), extending MLLB_Pytorch_Text_Classification_CNN.

    Uses parallel Conv1d filters over word n-grams followed by global max pooling over time,
    avoiding the large flattened dense layer of the baseline class notebook.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        num_filters: int = 64,
        kernel_sizes: Tuple[int, ...] = (3, 4, 5),
        dropout: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.emb_drop = nn.Dropout(dropout)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in kernel_sizes]
        )
        self.head_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.emb_drop(self.embedding(x))  # (B, T, E)
        emb = emb.permute(0, 2, 1)  # (B, E, T) — Conv1d expects channels first
        pooled = [F.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        cat = torch.cat(pooled, dim=1)  # (B, num_filters * len(kernels))
        return self.fc(self.head_drop(cat))


class SentimentLSTM(nn.Module):
    """Embedding + LSTM (unidirectional or bidirectional) classifier."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        bidirectional: bool = False,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.drop(self.embedding(x))
        _, (h_n, _) = self.lstm(emb)
        if self.bidirectional:
            feat = torch.cat([h_n[-2], h_n[-1]], dim=1)  # (B, 2*H)
        else:
            feat = h_n[-1]  # (B, H)
        return self.fc(self.drop(feat))


class AdditiveAttention(nn.Module):
    """Additive (Bahdanau) attention pooling over sequence states: (B, T, d) -> (B, d)."""

    def __init__(self, input_dim: int, attn_dim: int = 32):
        super().__init__()
        self.proj = nn.Linear(input_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self, h: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(torch.tanh(self.proj(h))).squeeze(-1)  # (B, T)
        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.softmax(scores, dim=1)  # (B, T), sums to 1 over time
        context = (alpha.unsqueeze(-1) * h).sum(dim=1)  # (B, d)
        return context, alpha


class SentimentGRUAttention(nn.Module):
    """GRU + Additive Attention with built-in ablation modes from the MLLB notebook exercises.

    mode:
      - 'gru_attn_masked':   GRU + Masked Additive Attention (full model)
      - 'gru_attn_unmasked': GRU + Unmasked Additive Attention (padding leakage ablation)
      - 'gru_last':          GRU last hidden state only (no attention ablation)
      - 'attn_only':         Masked Additive Attention directly on embeddings (no GRU ablation)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 64,
        hidden_dim: int = 64,
        attn_dim: int = 32,
        dropout: float = 0.3,
        mode: str = "gru_attn_masked",
    ):
        super().__init__()
        self.mode = mode
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)

        if mode != "attn_only":
            self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
            feat_dim = hidden_dim
        else:
            self.gru = None
            feat_dim = embed_dim

        if mode in ("gru_attn_masked", "gru_attn_unmasked", "attn_only"):
            self.attn = AdditiveAttention(feat_dim, attn_dim)
        else:
            self.attn = None

        self.fc = nn.Linear(feat_dim, 1)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]]:
        mask = x != 0  # (B, T), True on real tokens
        emb = self.drop(self.embedding(x))

        if self.mode == "gru_last":
            _, h_n = self.gru(emb)
            feat = h_n[-1]
            alpha = None
        elif self.mode == "attn_only":
            feat, alpha = self.attn(emb, mask=mask)
        elif self.mode == "gru_attn_unmasked":
            out, _ = self.gru(emb)
            feat, alpha = self.attn(out, mask=None)
        elif self.mode == "gru_attn_masked":
            out, _ = self.gru(emb)
            feat, alpha = self.attn(out, mask=mask)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        logit = self.fc(self.drop(feat))
        return (logit, alpha) if return_attention else logit


class MultiHeadSelfAttention(nn.Module):
    """Explicit Multi-Head Scaled Dot-Product Self-Attention with key padding mask."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q = self.W_q(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, H, T, T)
        if key_mask is not None:
            # key_mask: (B, T) True on valid tokens -> broadcast over heads & queries
            scores = scores.masked_fill(~key_mask[:, None, None, :], -1e9)

        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_drop(weights)
        out = torch.matmul(weights, v)  # (B, H, T, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(out), weights


class TransformerEncoderBlock(nn.Module):
    """Transformer Encoder block supporting Pre-LN and Post-LN ablation."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.2,
        norm_first: bool = True,
    ):
        super().__init__()
        self.norm_first = norm_first
        self.attn = MultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.norm_first:
            # Pre-LayerNorm (modern standard — more stable gradients)
            attn_out, weights = self.attn(self.ln1(x), key_mask=key_mask)
            x = x + self.drop(attn_out)
            x = x + self.drop(self.ffn(self.ln2(x)))
        else:
            # Post-LayerNorm (original Vaswani et al., 2017)
            attn_out, weights = self.attn(x, key_mask=key_mask)
            x = self.ln1(x + self.drop(attn_out))
            x = self.ln2(x + self.drop(self.ffn(x)))
        return x, weights


class TransformerClassifier(nn.Module):
    """PyTorch Transformer Encoder for IMDb sentiment analysis.

    Extends MLLB_Text_Classification_Transformer.ipynb (Keras) and
    TODO_Notebook_04_Simple_Transformer.ipynb with explicit padding masks,
    toggleable positional embeddings, and Pre-LN vs Post-LN ablation.
    """

    def __init__(
        self,
        vocab_size: int,
        max_len: int = 200,
        d_model: int = 64,
        num_heads: int = 4,
        d_ff: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        use_pos_emb: bool = True,
        norm_first: bool = True,
    ):
        super().__init__()
        self.use_pos_emb = use_pos_emb
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model) if use_pos_emb else None
        self.emb_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    norm_first=norm_first,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = nn.LayerNorm(d_model) if norm_first else nn.Identity()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        mask = x != 0  # (B, T)
        h = self.token_emb(x)
        if self.use_pos_emb and self.pos_emb is not None:
            pos = torch.arange(T, device=x.device).unsqueeze(0)
            h = h + self.pos_emb(pos)
        h = self.emb_drop(h)

        for block in self.blocks:
            h, _ = block(h, key_mask=mask)

        h = self.ln_final(h)
        # Masked mean pooling over non-padding tokens
        mask_f = mask.unsqueeze(-1).float()
        pooled = (h * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)
