"""Maze images + action labels + dense per-cell policy targets, with symmetry augmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data.generator import ACTIONS, IGNORE
from data.renderer import render_array

_DIRS = np.array([ACTIONS[a] for a in range(4)])  # (4, 2)


def _transform(grid: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """One of the 8 dihedral symmetries of a square grid (works on (N, N, ...) arrays)."""
    if flip:
        grid = np.swapaxes(grid, 0, 1)
    return np.rot90(grid, k, axes=(0, 1))


def _action_table(k: int, flip: bool, n: int) -> np.ndarray:
    """How action ids permute under a symmetry (derived numerically, so it cannot be wrong)."""
    rows, cols = np.indices((n, n))
    new_rows, new_cols = _transform(rows, k, flip), _transform(cols, k, flip)
    where = {(int(r), int(c)): (i, j) for (i, j), r, c in zip(np.ndindex(n, n), new_rows.ravel(), new_cols.ravel())}
    centre = (n // 2, n // 2)
    table = np.empty(4, dtype=np.int64)
    for a, (dr, dc) in enumerate(_DIRS):
        p0, p1 = np.array(where[centre]), np.array(where[(centre[0] + dr, centre[1] + dc)])
        delta = tuple(p1 - p0)
        table[a] = next(b for b, d in enumerate(_DIRS) if tuple(d) == delta)
    return table


class MazeVisionDataset(Dataset):
    """Each item: a rendered maze with agent + exit, the optimal action, and the full policy grid.

    Backwards compatible with datasets that only store ``samples`` (the policy grid is
    reconstructed from them).
    """

    def __init__(self, npz_path: str | Path, img_size: int | tuple = 132, augment: bool = False,
                 sample_indices: np.ndarray | None = None, seed: int = 0):
        data = np.load(Path(npz_path))
        self.mazes = data["mazes"]
        self.exits = data["exits"].astype(np.int64)
        self.samples = data["samples"].astype(np.int64)
        n_mazes, n = self.mazes.shape[:2]
        if "policy" in data.files:
            self.policy = data["policy"].astype(np.int64)
        else:
            self.policy = np.full((n_mazes, n, n), IGNORE, dtype=np.int64)
            m, x, y, a = self.samples.T
            self.policy[m, x, y] = a
        self.grid_size = n
        size = img_size[0] if isinstance(img_size, (tuple, list)) else img_size
        if size % n:
            raise ValueError("image size must be a multiple of the grid size")
        self.cell_size = size // n
        self.augment = augment
        self.indices = np.arange(len(self.samples)) if sample_indices is None else np.asarray(sample_indices)
        self.seed = seed
        self._rng: np.random.Generator | None = None
        self._tables = {(k, f): _action_table(k, f, n) for k in range(4) for f in (False, True)}

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def rng(self) -> np.random.Generator:
        if self._rng is None:  # one independent stream per DataLoader worker
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng([self.seed, info.id if info else 0, torch.initial_seed() % 2**31])
        return self._rng

    def get(self, idx: int, k: int = 0, flip: bool = False) -> dict:
        maze_idx, x, y, label = self.samples[self.indices[idx]]
        maze, policy = self.mazes[maze_idx], self.policy[maze_idx]
        agent = np.zeros_like(maze)
        agent[x, y] = 1
        goal = np.zeros_like(maze)
        goal[tuple(self.exits[maze_idx])] = 1
        if k or flip:
            table = self._tables[(k, flip)]
            maze, agent, goal = (_transform(g, k, flip) for g in (maze, agent, goal))
            policy = _transform(policy, k, flip)
            policy = np.where(policy == IGNORE, IGNORE, table[np.clip(policy, 0, 3)])
            label = table[label]
        agent_pos = np.argwhere(agent)[0]
        exit_pos = np.argwhere(goal)[0]
        image = render_array(np.ascontiguousarray(maze), agent_pos, exit_pos, self.cell_size)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))),  # uint8 (3, H, W)
            "action": torch.tensor(int(label), dtype=torch.long),
            "policy": torch.from_numpy(np.ascontiguousarray(policy)).long(),  # (N, N), IGNORE on walls/exit
            "agent": torch.from_numpy(agent_pos).long(),
        }

    def __getitem__(self, idx: int) -> dict:
        if self.augment:
            return self.get(idx, int(self.rng.integers(4)), bool(self.rng.integers(2)))
        return self.get(idx)


def split_by_maze(npz_path: str | Path, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample indices for train / val such that no maze appears in both."""
    samples = np.load(Path(npz_path))["samples"]
    maze_ids = np.unique(samples[:, 0])
    rng = np.random.default_rng(seed)
    rng.shuffle(maze_ids)
    val_mazes = maze_ids[: max(1, int(len(maze_ids) * val_fraction))]
    is_val = np.isin(samples[:, 0], val_mazes)
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)
