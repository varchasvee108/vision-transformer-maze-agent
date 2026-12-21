"""The looped solver: patch embedding, one weight-tied stack of local-attention blocks run
``n`` times, and a per-cell action head.

Nothing here depends on the grid size:
  * one token per maze cell (patch = cell), no absolute position embedding,
  * attention only over each cell's 3x3 neighbourhood, with a learned bias per relative offset,
  * the same blocks on every pass, with the input re-injected each time ("recall") and the
    state RMS-normalised between passes so it stays bounded over hundreds of passes.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

N_ACTIONS = 4


def neighbourhood(t: torch.Tensor) -> torch.Tensor:
    """(B, H, W, C) -> (B, H, W, 9, C): each cell's 3x3 neighbourhood (zeros past the border)."""
    _, h, w, _ = t.shape
    p = F.pad(t, (0, 0, 1, 1, 1, 1))
    return torch.stack([p[:, dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], dim=3)


class LocalAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.offset_bias = nn.Parameter(torch.zeros(heads, 9))  # relative position: which neighbour

    def forward(self, x: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
        """x: (B, H, W, C); inside: (H, W, 9) bool, False where a neighbour is off the grid."""
        b, h, w, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, h, w, self.heads, self.head_dim)
        k = neighbourhood(k).view(b, h, w, 9, self.heads, self.head_dim)
        v = neighbourhood(v).view(b, h, w, 9, self.heads, self.head_dim)
        scores = torch.einsum("bhwnd,bhwknd->bhwnk", q, k) / math.sqrt(self.head_dim)
        scores = scores + self.offset_bias.to(scores.dtype)
        scores = scores.masked_fill(~inside[None, :, :, None, :], float("-inf"))
        out = torch.einsum("bhwnk,bhwknd->bhwnd", scores.softmax(-1), v)
        return self.proj(out.reshape(b, h, w, c))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.norm1, self.attn = nn.RMSNorm(dim), LocalAttention(dim, heads)
        self.norm2 = nn.RMSNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor, inside: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), inside)
        return x + self.mlp(self.norm2(x))


class LoopedSolver(nn.Module):
    def __init__(self, dim: int = 128, heads: int = 4, blocks_per_loop: int = 2, mlp_ratio: float = 2.0,
                 cell_px: int = 8):
        super().__init__()
        self.cell_px = cell_px
        self.embed = nn.Conv2d(3, dim, kernel_size=cell_px, stride=cell_px)
        self.blocks = nn.ModuleList(Block(dim, heads, mlp_ratio) for _ in range(blocks_per_loop))
        self.state_norm = nn.RMSNorm(dim)
        self.head = nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, N_ACTIONS))
        self._inside: dict[tuple, torch.Tensor] = {}

    def encode(self, image: torch.Tensor) -> torch.Tensor:
        """(B, 3, N*px, N*px) -> (B, N, N, C) one token per cell."""
        return self.embed(image * 2 - 1).permute(0, 2, 3, 1)

    def inside(self, h: int, w: int, device) -> torch.Tensor:
        key = (h, w, str(device))
        if key not in self._inside:
            ones = torch.ones(1, h, w, 1, device=device)
            self._inside[key] = neighbourhood(ones)[0, ..., 0] > 0
        return self._inside[key]

    def step(self, state: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        """One pass: re-inject the input, run the shared blocks, renormalise."""
        x = state + inp
        inside = self.inside(x.shape[1], x.shape[2], x.device)
        for blk in self.blocks:
            x = blk(x, inside)
        return self.state_norm(x)

    def loop(self, inp: torch.Tensor, n: int, state: torch.Tensor | None = None,
             grad_checkpoint: bool = False) -> torch.Tensor:
        state = torch.zeros_like(inp) if state is None else state
        for _ in range(n):
            if grad_checkpoint and torch.is_grad_enabled():
                state = checkpoint(self.step, state, inp, use_reentrant=False)
            else:
                state = self.step(state, inp)
        return state

    def logits(self, state: torch.Tensor) -> torch.Tensor:
        """(B, N, N, C) -> (B, N, N, 4) action logits for every cell."""
        return self.head(state)

    def forward(self, image: torch.Tensor, n_loops: int) -> torch.Tensor:
        return self.logits(self.loop(self.encode(image), n_loops))

    @torch.no_grad()
    def trace(self, image: torch.Tensor, n_loops: int, every: int = 1):
        """Yields (pass index, predicted actions (B, N, N)) every ``every`` passes, for evals and visuals."""
        inp = self.encode(image)
        state = torch.zeros_like(inp)
        for i in range(1, n_loops + 1):
            state = self.step(state, inp)
            if i % every == 0 or i == n_loops:
                yield i, self.logits(state).argmax(-1)
