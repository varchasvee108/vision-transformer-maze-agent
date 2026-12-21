"""How well a predicted action grid solves a maze."""

from __future__ import annotations

import numpy as np

from data.generator import ACTIONS, IGNORE
from looped.mazes import Maze

_STEP = np.array([ACTIONS[a] for a in range(4)])


def cell_accuracy(maze: Maze, actions: np.ndarray) -> float:
    """Share of free non-exit cells whose predicted move is the optimal one."""
    mask = maze.policy != IGNORE
    return float((actions[mask] == maze.policy[mask]).mean())


def walk(maze: Maze, actions: np.ndarray, start: tuple[int, int]) -> tuple[list[tuple[int, int]], bool]:
    """Follow the predicted moves from ``start``. Success = reach the exit in exactly the
    shortest-path number of steps (anything else means a wrong turn, a wall or a loop)."""
    pos = start
    path = [pos]
    for _ in range(int(maze.dist[start])):
        dx, dy = _STEP[int(actions[pos])]
        nxt = (pos[0] + int(dx), pos[1] + int(dy))
        n = maze.size
        if not (0 <= nxt[0] < n and 0 <= nxt[1] < n) or maze.walls[nxt]:
            return path, False
        pos = nxt
        path.append(pos)
    return path, pos == maze.exit


def solved(maze: Maze, actions: np.ndarray) -> bool:
    """The hardest start: the cell farthest from the exit reaches it on the optimal path."""
    return walk(maze, actions, maze.farthest())[1]


def perfect(maze: Maze, actions: np.ndarray) -> bool:
    """Every free cell points the right way (the whole BFS tree is right)."""
    return cell_accuracy(maze, actions) == 1.0
