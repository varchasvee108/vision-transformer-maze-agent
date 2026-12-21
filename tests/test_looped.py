"""Unit tests for the looped solver: targets, metrics, and size-agnostic model shapes (CPU, fast)."""

import numpy as np
import pytest
import torch

from data.generator import IGNORE, MazeTransitionGenerator
from looped.config import LoopedConfig
from looped.mazes import MazeMaker, bfs, collate, fixed_set
from looped.metrics import cell_accuracy, perfect, solved, walk
from looped.model import LoopedSolver, neighbourhood


@pytest.mark.parametrize("n", [5, 9, 15])
def test_bfs_matches_v02_policy(n):
    gen = MazeTransitionGenerator(n, seed=3)
    walls = gen.generate_solvable_maze()
    exit_pos = (n - 1, n - 1)
    policy, dist = bfs(walls, exit_pos)
    assert (policy == gen.policy_grid(walls, exit_pos)).all()
    assert dist[exit_pos] == 0 and (dist[walls == 1] == -1).all() and (dist[walls == 0] >= 0).all()


def test_maker_gives_perfect_mazes_with_targets_everywhere():
    make = MazeMaker(0)
    for _ in range(40):
        m = make(9)
        free = m.walls == 0
        assert free.sum() == 2 * 25 - 1  # 5x5 rooms joined by 24 passages: a tree
        assert ((m.policy != IGNORE) == (free & (m.dist > 0))).all()


def test_fixed_set_is_reproducible():
    a, b = fixed_set(11, 3, 5), fixed_set(11, 3, 5)
    assert all((x.walls == y.walls).all() and x.exit == y.exit for x, y in zip(a, b))
    assert not (fixed_set(11, 1, 6)[0].walls == a[0].walls).all()


def test_metrics_on_the_true_policy_and_a_broken_one():
    m = MazeMaker(1)(11)
    assert cell_accuracy(m, m.policy) == 1.0 and solved(m, m.policy) and perfect(m, m.policy)
    path, ok = walk(m, m.policy, m.farthest())
    assert ok and len(path) == m.dist.max() + 1
    wrong = m.policy.copy()
    x, y = m.farthest()
    wrong[x, y] = (m.policy[x, y] + 1) % 4  # first move wrong
    assert not solved(m, wrong) and not perfect(m, wrong)


def test_neighbourhood_order_and_border():
    t = torch.arange(9.0).view(1, 3, 3, 1)
    nb = neighbourhood(t)[0, 1, 1, :, 0]
    assert nb.tolist() == list(range(9))  # centre cell sees the whole grid, row-major
    corner = neighbourhood(t)[0, 0, 0, :, 0]
    assert corner[:4].tolist() == [0, 0, 0, 0] and corner[4] == 0 and corner[8] == 4


@pytest.mark.parametrize("n", [7, 13, 21])
def test_one_model_any_size(n):
    torch.manual_seed(0)
    model = LoopedSolver(dim=32, heads=4, blocks_per_loop=1, cell_px=4).eval()
    batch = collate([MazeMaker(n)(n) for _ in range(2)], cell_px=4)
    with torch.no_grad():
        out = model(batch["image"], n_loops=3)
    assert out.shape == (2, n, n, 4) and torch.isfinite(out).all()


def test_state_stays_bounded_over_many_passes():
    model = LoopedSolver(dim=32, heads=4, blocks_per_loop=1, cell_px=4).eval()
    image = collate([MazeMaker(0)(9)], cell_px=4)["image"]
    with torch.no_grad():
        state = model.loop(model.encode(image), 500)
    assert torch.isfinite(state).all() and state.pow(2).mean().sqrt() < 10


def test_information_moves_at_most_one_cell_per_block():
    """Changing a far corner must not change a cell's output until enough passes have run."""
    torch.manual_seed(0)
    # float64: a signal that crossed 8 cells is ~1e-12, below float32 resolution
    model = LoopedSolver(dim=16, heads=2, blocks_per_loop=1, cell_px=4).double().eval()
    a = collate([MazeMaker(0)(9)], cell_px=4)["image"].double()
    b = a.clone()
    b[..., :4, :4] = 1 - b[..., :4, :4]  # flip cell (0, 0); cell (8, 8) is 8 cells away
    with torch.no_grad():
        for passes, should_differ in [(7, False), (8, True)]:
            d = (model(a, passes) - model(b, passes))[0, 8, 8].abs().max()
            assert bool(d > 0) == should_differ


def test_config_loads_and_rejects_even_sizes():
    cfg = LoopedConfig.load("config/looped.toml")
    assert max(cfg.data.train_sizes) < max(cfg.eval.sizes)
    with pytest.raises(ValueError):
        LoopedConfig.load("config/looped.toml", ["data.train_sizes=[8, 10]"])
