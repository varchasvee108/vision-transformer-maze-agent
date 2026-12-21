"""Drawing a maze and the solver's current guess in the house style (PIL)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

from data.generator import IGNORE
from looped.mazes import Maze
from viz import theme as T

WALL = T.CARD
FLOOR = T.TRACK
WRONG = T.DIM


def maze_image(maze: Maze, actions: np.ndarray | None, px: int, glow: np.ndarray | None = None) -> Image.Image:
    """Walls dark, floor gray; cells whose predicted move is optimal turn orange.

    ``glow`` (N, N) in [0, 1] optionally fades cells in (for smooth video transitions)."""
    n = maze.size
    colors = np.empty((n, n, 3), dtype=np.uint8)
    colors[...] = FLOOR
    colors[maze.walls == 1] = WALL
    if actions is not None:
        target = maze.policy != IGNORE
        right = target & (actions == maze.policy)
        wrong = target & ~right
        g = np.ones((n, n)) if glow is None else glow
        for mask, col in ((right, T.ORANGE), (wrong, WRONG)):
            for i, j in np.argwhere(mask):
                colors[i, j] = T.mix(FLOOR, col, float(g[i, j]))
    colors[maze.exit] = T.TEXT
    img = Image.fromarray(np.repeat(np.repeat(colors, px, 0), px, 1))
    return img


def draw_path(img: Image.Image, path: list[tuple[int, int]], px: int, upto: int | None = None,
              color=T.TEXT, width: int | None = None) -> None:
    """The route from a start cell, drawn through cell centres; ``upto`` limits how much is shown."""
    pts = [(c * px + px / 2, r * px + px / 2) for r, c in path[: (upto or len(path)) + 1]]
    d = ImageDraw.Draw(img)
    w = width or max(2, px // 3)
    if len(pts) >= 2:
        d.line(pts, fill=color, width=w, joint="curve")
    x, y = pts[-1]
    r = max(3, px // 2)
    d.ellipse([x - r, y - r, x + r, y + r], fill=color)


def mark(img: Image.Image, cell: tuple[int, int], px: int, color=T.TEXT, ring: bool = True) -> None:
    d = ImageDraw.Draw(img)
    r, c = cell
    x, y, s = c * px + px / 2, r * px + px / 2, px * 0.9
    if ring:
        d.ellipse([x - s, y - s, x + s, y + s], outline=color, width=max(2, px // 4))
    else:
        d.ellipse([x - s / 2, y - s / 2, x + s / 2, y + s / 2], fill=color)
