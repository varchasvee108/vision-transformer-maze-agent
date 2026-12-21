"""Mazes of any odd size: generation, exact BFS targets, rendering, and an endless training stream."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import IterableDataset

from data.generator import ACTIONS, IGNORE, REVERSE, MazeTransitionGenerator
from data.renderer import EXIT, FLOOR, WALL
from maze_dataset.dataset import _action_table, _transform


@dataclass
class Maze:
    walls: np.ndarray  # (N, N) uint8, 1 = wall
    exit: tuple[int, int]
    policy: np.ndarray  # (N, N) int64: optimal action per free cell, IGNORE on walls and the exit
    dist: np.ndarray  # (N, N) int64: shortest-path length to the exit, -1 on walls

    @property
    def size(self) -> int:
        return len(self.walls)

    def farthest(self) -> tuple[int, int]:
        return tuple(int(v) for v in np.unravel_index(self.dist.argmax(), self.dist.shape))


def bfs(walls: np.ndarray, exit_pos: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Optimal action and distance to the exit for every free cell."""
    n = len(walls)
    policy = np.full((n, n), IGNORE, dtype=np.int64)
    dist = np.full((n, n), -1, dtype=np.int64)
    dist[exit_pos] = 0
    queue = deque([exit_pos])
    while queue:
        x, y = queue.popleft()
        for action, (dx, dy) in ACTIONS.items():
            nx, ny = x + dx, y + dy
            if 0 <= nx < n and 0 <= ny < n and walls[nx, ny] == 0 and dist[nx, ny] < 0:
                dist[nx, ny] = dist[x, y] + 1
                policy[nx, ny] = REVERSE[action]
                queue.append((nx, ny))
    return policy, dist


class MazeMaker:
    """Random perfect mazes of a given size, with a random exit and a random dihedral symmetry
    (the DFS always carves from a corner; the symmetry removes that bias)."""

    def __init__(self, seed: int | np.random.SeedSequence):
        self.rng = np.random.default_rng(seed)
        self._gens: dict[int, MazeTransitionGenerator] = {}
        self._tables: dict[int, dict] = {}

    def __call__(self, n: int) -> Maze:
        if n not in self._gens:
            self._gens[n] = MazeTransitionGenerator(n, seed=int(self.rng.integers(2**31)))
            self._tables[n] = {(k, f): _action_table(k, f, n) for k in range(4) for f in (False, True)}
        walls = self._gens[n].generate_solvable_maze()
        k, flip = int(self.rng.integers(4)), bool(self.rng.integers(2))
        walls = np.ascontiguousarray(_transform(walls, k, flip))
        free = np.argwhere(walls == 0)
        exit_pos = tuple(int(v) for v in free[self.rng.integers(len(free))])
        policy, dist = bfs(walls, exit_pos)
        return Maze(walls, exit_pos, policy, dist)


def render(mazes: list[Maze], cell_px: int) -> torch.Tensor:
    """(B, 3, N*px, N*px) float images in [0, 1], in the v0.2 colours: white floor, black walls,
    green exit. There is no agent: the model labels every cell at once."""
    palette = np.array([FLOOR, WALL], dtype=np.uint8)
    imgs = []
    for m in mazes:
        grid = palette[m.walls]
        grid[m.exit] = EXIT
        imgs.append(np.repeat(np.repeat(grid, cell_px, axis=0), cell_px, axis=1))
    return torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).float() / 255.0


def collate(mazes: list[Maze], cell_px: int) -> dict[str, torch.Tensor]:
    return {"image": render(mazes, cell_px),
            "policy": torch.from_numpy(np.stack([m.policy for m in mazes]))}


def fixed_set(n: int, count: int, seed: int) -> list[Maze]:
    """A reproducible set of mazes (same seed + size -> same mazes)."""
    make = MazeMaker(np.random.SeedSequence([seed, n]))
    return [make(n) for _ in range(count)]


class MazeStream(IterableDataset):
    """Endless batches of fresh mazes, one random size per batch. Never repeats a maze, so there
    is nothing to overfit; each DataLoader worker draws from its own seed."""

    def __init__(self, sizes: tuple[int, ...], batch_size: int, cell_px: int, seed: int):
        self.sizes, self.batch_size, self.cell_px, self.seed = sizes, batch_size, cell_px, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        make = MazeMaker(np.random.SeedSequence([self.seed, info.id if info else 0]))
        while True:
            n = int(make.rng.choice(self.sizes))
            yield collate([make(n) for _ in range(self.batch_size)], self.cell_px)
