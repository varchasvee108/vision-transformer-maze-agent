"""Procedural perfect mazes (randomised DFS) and exact BFS shortest-path policies."""

from __future__ import annotations

from collections import deque

import numpy as np

# action id -> (d_row, d_col)
ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ACTION_NAMES = {0: "UP", 1: "DOWN", 2: "LEFT", 3: "RIGHT"}
REVERSE = {0: 1, 1: 0, 2: 3, 3: 2}
IGNORE = -100  # policy value for walls and the exit cell


class MazeTransitionGenerator:
    def __init__(self, grid_size: int = 11, seed: int | None = None):
        if grid_size % 2 != 1:
            raise ValueError("grid_size must be odd")
        self.grid_size = grid_size
        self.rng = np.random.default_rng(seed)

    def generate_solvable_maze(self) -> np.ndarray:
        """1 = wall, 0 = free. Iterative DFS (no recursion limit), carved from (0, 0)."""
        N = self.grid_size
        maze = np.ones((N, N), dtype=np.uint8)
        maze[0, 0] = 0
        stack = [(0, 0)]
        steps = np.array([(0, 2), (0, -2), (2, 0), (-2, 0)])
        while stack:
            x, y = stack[-1]
            options = [
                (dx, dy) for dx, dy in steps
                if 0 <= x + dx < N and 0 <= y + dy < N and maze[x + dx, y + dy] == 1
            ]
            if not options:
                stack.pop()
                continue
            dx, dy = options[self.rng.integers(len(options))]
            maze[x + dx // 2, y + dy // 2] = 0
            maze[x + dx, y + dy] = 0
            stack.append((x + dx, y + dy))
        return maze

    def policy_grid(self, maze: np.ndarray, exit_pos: tuple[int, int]) -> np.ndarray:
        """Optimal action for every free cell (BFS from the exit); IGNORE for walls / exit."""
        N = self.grid_size
        policy = np.full((N, N), IGNORE, dtype=np.int16)
        queue, seen = deque([exit_pos]), {exit_pos}
        while queue:
            x, y = queue.popleft()
            for action, (dx, dy) in ACTIONS.items():
                nx, ny = x + dx, y + dy
                if 0 <= nx < N and 0 <= ny < N and maze[nx, ny] == 0 and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    queue.append((nx, ny))
                    policy[nx, ny] = REVERSE[action]  # step back towards (x, y)
        return policy

    def generate_policy_samples(self) -> list[dict]:
        maze = self.generate_solvable_maze()
        free = np.argwhere(maze == 0)
        exit_pos = tuple(int(v) for v in free[self.rng.integers(len(free))])
        policy = self.policy_grid(maze, exit_pos)
        return [
            {"maze": maze, "start": (int(x), int(y)), "exit": exit_pos, "label": int(policy[x, y])}
            for x, y in free
            if policy[x, y] != IGNORE
        ]
