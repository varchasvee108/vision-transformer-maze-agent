"""Data pipeline correctness: BFS labels, rendering, and label-consistent augmentation."""

import numpy as np
import pytest

from data.generator import ACTIONS, IGNORE, MazeTransitionGenerator
from data.processor import generate_full_dataset
from data.renderer import MazeRenderer
from maze_dataset.dataset import MazeVisionDataset, split_by_maze


def follow_policy(maze, policy, start, exit_pos):
    pos, steps = tuple(start), 0
    while pos != tuple(exit_pos):
        dx, dy = ACTIONS[int(policy[pos])]
        pos = (pos[0] + dx, pos[1] + dy)
        assert maze[pos] == 0, "policy walked into a wall"
        steps += 1
        assert steps < maze.size
    return steps


def test_policy_reaches_exit_from_every_cell():
    gen = MazeTransitionGenerator(11, seed=0)
    for _ in range(20):
        maze = gen.generate_solvable_maze()
        free = np.argwhere(maze == 0)
        exit_pos = tuple(free[0])
        policy = gen.policy_grid(maze, exit_pos)
        assert policy[exit_pos] == IGNORE and (policy[maze == 1] == IGNORE).all()
        for cell in free[1:]:
            follow_policy(maze, policy, cell, exit_pos)


def test_renderer_is_pixel_exact():
    maze = np.zeros((11, 11), np.uint8)
    img = np.asarray(MazeRenderer(11, (132, 132)).render(maze, (0, 0), (10, 10)))
    assert (img[:12, :12] == [255, 0, 0]).all()
    assert (img[12, 12] == 255).all(), "agent colour must not bleed into the neighbouring cell"
    assert (img[-12:, -12:] == [0, 255, 0]).all()


@pytest.fixture(scope="module")
def tiny_npz(tmp_path_factory):
    path = tmp_path_factory.mktemp("maze") / "maze.npz"
    generate_full_dataset(num_mazes=20, grid_size=11, save_path=str(path), seed=0)
    return path


@pytest.mark.parametrize("k", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_augmentation_keeps_labels_optimal(tiny_npz, k, flip):
    ds = MazeVisionDataset(tiny_npz, 132)
    for idx in range(0, len(ds), 97):
        item = ds.get(idx, k, flip)
        img = item["image"].numpy().transpose(1, 2, 0)
        grid = img[6::12, 6::12]  # cell centres
        maze = (grid.sum(-1) == 0).astype(np.uint8)
        exit_pos = tuple(np.argwhere((grid == [0, 255, 0]).all(-1))[0])
        agent = tuple(item["agent"].tolist())
        assert (grid[agent] == [255, 0, 0]).all()
        # labels must equal a fresh BFS on the *transformed* maze
        policy = MazeTransitionGenerator(11).policy_grid(maze, exit_pos)
        assert int(item["action"]) == policy[agent]
        assert (item["policy"].numpy() == policy).all()


def test_split_has_no_shared_mazes(tiny_npz):
    train, val = split_by_maze(tiny_npz, 0.25, seed=0)
    samples = np.load(tiny_npz)["samples"]
    assert not set(samples[train, 0]) & set(samples[val, 0])
    assert len(train) + len(val) == len(samples)


def test_policy_reconstructed_from_samples_matches(tiny_npz, tmp_path):
    data = dict(np.load(tiny_npz))
    legacy = tmp_path / "legacy.npz"
    np.savez(legacy, mazes=data["mazes"], exits=data["exits"], samples=data["samples"])
    assert (MazeVisionDataset(legacy).policy == MazeVisionDataset(tiny_npz).policy).all()
