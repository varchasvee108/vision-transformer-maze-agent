from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Non-overlapping patches; with patch_size == cell size every token is one maze cell."""

    def __init__(self, img_size: int = 132, patch_size: int = 12, in_channels: int = 3, embd_dim: int = 256):
        super().__init__()
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2
        self.proj = nn.Conv2d(in_channels, embd_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, C)


class PositionEmbedding(nn.Module):
    """Factorised 2D (row + column) learned embeddings, plus one for the CLS slot."""

    def __init__(self, num_patches: int, n_embd: int, grid_size: int = 11):
        super().__init__()
        if grid_size * grid_size != num_patches:
            raise ValueError("num_patches must equal grid_size ** 2")
        self.row_embd = nn.Parameter(torch.randn(grid_size, n_embd) * 0.02)
        self.col_embd = nn.Parameter(torch.randn(grid_size, n_embd) * 0.02)
        self.cls_token_embd = nn.Parameter(torch.randn(1, 1, n_embd) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        C = x.shape[-1]
        grid = (self.row_embd[:, None] + self.col_embd[None]).reshape(1, -1, C)
        return x + torch.cat([self.cls_token_embd, grid], dim=1)


class Attention(nn.Module):
    def __init__(self, n_embd: int, num_heads: int, dropout: float):
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        if return_attn:  # explicit path, only for visualisation
            weights = torch.softmax((q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5, dim=-1)
            y = weights @ v
            weights = weights.mean(1)  # average over heads -> (B, T, T)
        else:  # fused flash / memory-efficient kernel
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
            weights = None
        return self.proj(y.transpose(1, 2).reshape(B, T, C)), weights


class TransformerBlock(nn.Module):
    def __init__(self, n_embd: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        hidden = int(mlp_ratio * n_embd)
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = Attention(n_embd, num_heads, dropout)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(nn.Linear(n_embd, hidden), nn.GELU(), nn.Linear(hidden, n_embd), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        attn_out, weights = self.attn(self.ln_1(x), return_attn)
        x = x + self.drop(attn_out)
        x = x + self.mlp(self.ln_2(x))
        return (x, weights) if return_attn else x
