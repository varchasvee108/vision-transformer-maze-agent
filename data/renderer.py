"""Vectorised maze rendering: one maze cell == one ``cell_size`` x ``cell_size`` pixel block.

Colours match the original renderer (white floor, black walls, green exit, red agent), so
images rendered by either version are interchangeable.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

FLOOR = (255, 255, 255)
WALL = (0, 0, 0)
EXIT = (0, 255, 0)
AGENT = (255, 0, 0)


def render_array(maze: np.ndarray, agent_pos, exit_pos, cell_size: int) -> np.ndarray:
    """Return an (H, W, 3) uint8 image. Pixel-exact cells (no 1-px bleed into neighbours)."""
    grid = np.where(maze[..., None] == 1, np.array(WALL, np.uint8), np.array(FLOOR, np.uint8))
    grid[int(exit_pos[0]), int(exit_pos[1])] = EXIT
    grid[int(agent_pos[0]), int(agent_pos[1])] = AGENT
    return np.repeat(np.repeat(grid, cell_size, axis=0), cell_size, axis=1)


class MazeRenderer:
    def __init__(self, grid_size: int = 11, image_size=(132, 132)):
        size = image_size[0] if isinstance(image_size, (tuple, list)) else image_size
        if size % grid_size:
            raise ValueError("image_size must be a multiple of grid_size")
        self.grid_size = grid_size
        self.image_size = (size, size)
        self.cell_size = size // grid_size

    def render_array(self, maze, agent_pos, exit_pos) -> np.ndarray:
        return render_array(maze, agent_pos, exit_pos, self.cell_size)

    def render(self, maze, agent_pos, exit_pos) -> Image.Image:
        return Image.fromarray(self.render_array(maze, agent_pos, exit_pos))
