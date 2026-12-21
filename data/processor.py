"""Generate the maze dataset (``make generate-data``).

Stores per maze: the wall grid, exit and the full BFS policy grid; plus the flat
(maze_idx, row, col, action) sample table (one row per free, non-exit cell).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm

from core.config import Config
from data.generator import IGNORE, MazeTransitionGenerator


def generate_full_dataset(num_mazes: int = 10_000, grid_size: int = 11, save_path: str = "data/maze_data.npz", seed: int = 1008):
    generator = MazeTransitionGenerator(grid_size=grid_size, seed=seed)
    mazes, exits, policies, samples = [], [], [], []
    for maze_idx in tqdm(range(num_mazes), desc="Generating mazes"):
        maze = generator.generate_solvable_maze()
        free = np.argwhere(maze == 0)
        exit_pos = tuple(int(v) for v in free[generator.rng.integers(len(free))])
        policy = generator.policy_grid(maze, exit_pos)
        mazes.append(maze)
        exits.append(exit_pos)
        policies.append(policy)
        for x, y in np.argwhere(policy != IGNORE):
            samples.append((maze_idx, x, y, policy[x, y]))

    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mazes=np.asarray(mazes, dtype=np.uint8),
        exits=np.asarray(exits, dtype=np.uint16),
        policy=np.asarray(policies, dtype=np.int16),
        samples=np.asarray(samples, dtype=np.uint32),
    )
    print(f"Saved {num_mazes} mazes / {len(samples):,} samples -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/base.toml")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    cfg = Config.load(args.config, args.overrides)
    generate_full_dataset(cfg.data.num_mazes, cfg.data.grid_size, cfg.data.npz_path, cfg.project.seed)
