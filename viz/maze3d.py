"""The maze as a small 3D game board (PyVista, off-screen).

Walls are extruded blocks, the floor is a grid of tiles, the exit is a light beacon. Tiles whose
predicted move is already optimal rise a little and turn orange; a ball rolls the solved route.
Text is drawn afterwards with PIL in the house fonts (``project`` gives pixel positions).
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk

from data.generator import IGNORE
from looped.mazes import Maze
from viz import theme as T

pv.OFF_SCREEN = True

WALL_H = 0.9  # wall height, in cells
TILE_H = 0.06  # resting floor tile thickness
LIT_H = 0.22  # a lit (correct) tile pops up to this
GAP = 0.08  # gap between tiles, so the grid reads as tiles


def _hexs(c) -> str:
    return T.hexs(c)


def _boxes(centres: np.ndarray, sx: float, sy: float, heights: np.ndarray, base: float = 0.0) -> pv.PolyData:
    """One mesh of axis-aligned boxes: (row, col) centres, footprint sx x sy, per-box height."""
    if len(centres) == 0:
        return pv.PolyData()
    cube = pv.Cube(center=(0, 0, 0.5), x_length=1, y_length=1, z_length=1).triangulate()
    pts = np.asarray(cube.points)
    faces = np.asarray(cube.faces).reshape(-1, 4)
    n, k = len(centres), len(pts)
    all_pts = np.empty((n * k, 3))
    for i, ((r, c), h) in enumerate(zip(centres, heights)):
        p = pts * (sx, sy, h)
        all_pts[i * k:(i + 1) * k] = p + (c, -r, base)  # x = column, y = -row: the image orientation
    all_faces = np.concatenate([faces + np.array([0, i * k, i * k, i * k]) for i in range(n)])
    return pv.PolyData(all_pts, all_faces.ravel())


class MazeBoard:
    def __init__(self, maze: Maze, size: tuple[int, int]):
        self.maze = maze
        n = maze.size
        self.p = pv.Plotter(off_screen=True, window_size=size, lighting="none")
        self.p.set_background(_hexs(T.BG))
        walls = np.argwhere(maze.walls == 1)
        self.p.add_mesh(_boxes(walls, 1.0, 1.0, np.full(len(walls), WALL_H)), color=_hexs(T.TRACK),
                        smooth_shading=False, ambient=0.18, diffuse=0.85, specular=0.15)
        # a plinth under the whole board
        self.p.add_mesh(_boxes(np.array([[(n - 1) / 2, (n - 1) / 2]]), n + 0.6, n + 0.6, np.array([0.35]), -0.35),
                        color=_hexs(T.CARD), ambient=0.3, diffuse=0.6)
        self.free = np.argwhere(maze.walls == 0)
        self.targets = maze.policy[tuple(self.free.T)] != IGNORE
        er, ec = maze.exit
        beacon = pv.Cylinder(center=(ec, -er, 1.6), direction=(0, 0, 1), radius=0.28, height=3.2, resolution=40)
        self.p.add_mesh(beacon, color=_hexs(T.TEXT), opacity=0.35, lighting=False)
        self.p.add_mesh(pv.Cylinder(center=(ec, -er, 0.12), direction=(0, 0, 1), radius=0.42, height=0.24,
                                    resolution=40), color=_hexs(T.TEXT), ambient=0.6)
        self.p.add_light(pv.Light(position=(-0.4 * n, 0.9 * n, 1.6 * n), focal_point=(n / 2, -n / 2, 0), intensity=0.95))
        self.p.add_light(pv.Light(position=(1.6 * n, -1.4 * n, 0.8 * n), focal_point=(n / 2, -n / 2, 0), intensity=0.35))
        self.p.enable_anti_aliasing("ssaa")
        self._dynamic: list = []

    def look(self, azimuth: float, elevation: float, zoom: float = 1.0) -> None:
        n = self.maze.size
        cx, cy = (n - 1) / 2, -(n - 1) / 2
        d = 2.35 * n
        a, e = np.radians(azimuth), np.radians(elevation)
        eye = (cx + d * np.cos(e) * np.cos(a), cy + d * np.cos(e) * np.sin(a), d * np.sin(e))
        self.p.camera_position = [eye, (cx, cy, 0.0), (0, 0, 1)]
        self.p.camera.view_angle = 30
        self.p.camera.zoom(zoom)

    def clear(self) -> None:
        for a in self._dynamic:
            self.p.remove_actor(a, render=False)
        self._dynamic = []

    def tiles(self, lit: np.ndarray, rise: np.ndarray | None = None) -> None:
        """lit: (n_free,) bool per free cell (correct move); rise in [0, 1] animates the pop-up."""
        rise = np.ones(len(self.free)) if rise is None else rise
        on = lit & self.targets
        off = ~on
        s = 1 - GAP
        if off.any():
            self._dynamic.append(self.p.add_mesh(_boxes(self.free[off], s, s, np.full(off.sum(), TILE_H)),
                                                 color=_hexs(T.DIM), ambient=0.25, diffuse=0.7))
        if on.any():
            h = TILE_H + (LIT_H - TILE_H) * rise[on]
            self._dynamic.append(self.p.add_mesh(_boxes(self.free[on], s, s, h), color=_hexs(T.ORANGE),
                                                 ambient=0.45, diffuse=0.75, specular=0.3, specular_power=30))

    def ball(self, rc: tuple[float, float], trail: np.ndarray | None = None) -> None:
        r, c = rc
        self._dynamic.append(self.p.add_mesh(pv.Sphere(radius=0.46, center=(c, -r, LIT_H + 0.46),
                                                       theta_resolution=40, phi_resolution=40),
                                             color=_hexs(T.TEXT), ambient=0.35, specular=0.6, specular_power=40))
        if trail is not None and len(trail) >= 2:
            pts = np.c_[trail[:, 1], -trail[:, 0], np.full(len(trail), LIT_H + 0.05)]
            self._dynamic.append(self.p.add_mesh(pv.lines_from_points(pts), color=_hexs(T.TEXT), line_width=5,
                                                 lighting=False))

    def image(self) -> np.ndarray:
        self.p.render()
        return self.p.screenshot(return_img=True)

    def project(self, rc: tuple[float, float], z: float = 0.0) -> tuple[float, float]:
        coord = vtk.vtkCoordinate()
        coord.SetCoordinateSystemToWorld()
        coord.SetValue(float(rc[1]), float(-rc[0]), float(z))
        x, y = coord.GetComputedDoubleDisplayValue(self.p.renderer)
        return x, self.p.window_size[1] - y

    def close(self) -> None:
        self.p.close()
