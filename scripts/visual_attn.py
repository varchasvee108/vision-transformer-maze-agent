"""Closed-loop evaluation + attention-rollout GIFs on *held-out* mazes.

1. Solve rate: run the policy greedily from random start cells of N validation mazes
   (batched), counting success when the agent reaches the exit within a step budget.
2. GIFs: for a few rollouts, render each step with the attention-rollout heatmap overlaid.

    python -m scripts.visual_attn --checkpoint outputs/checkpoints/last.ckpt
    python -m scripts.visual_attn --num-eval 2000 --num-gifs 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from data.generator import ACTIONS  # noqa: E402
from data.renderer import render_array  # noqa: E402
from maze_dataset.dataset import split_by_maze  # noqa: E402
from scripts.infer import load_model  # noqa: E402

DIRS = np.array([ACTIONS[a] for a in range(4)])


def attention_rollout(attn_maps: list[torch.Tensor]) -> torch.Tensor:
    """Abnar & Zuidema (2020): multiply (attention + identity) through the layers. -> (B, T, T)"""
    result = None
    for attn in attn_maps:
        a = attn.float()
        a = a + torch.eye(a.shape[-1], device=a.device)
        a = a / a.sum(-1, keepdim=True)
        result = a if result is None else a @ result
    return result


def cls_heatmap(rollout: torch.Tensor, grid: int) -> np.ndarray:
    heat = rollout[:, 0, 1:].reshape(-1, grid, grid)
    heat = heat / heat.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return heat.cpu().numpy()


def step_agents(mazes: np.ndarray, agents: np.ndarray, actions: np.ndarray) -> np.ndarray:
    n = mazes.shape[1]
    nxt = agents + DIRS[actions]
    inside = (nxt >= 0).all(1) & (nxt < n).all(1)
    nxt_c = np.clip(nxt, 0, n - 1)
    free = mazes[np.arange(len(mazes)), nxt_c[:, 0], nxt_c[:, 1]] == 0
    return np.where((inside & free)[:, None], nxt, agents)


@torch.no_grad()
def batched_rollouts(model, mazes, exits, starts, cell, max_steps, return_attn=False):
    """Greedy rollouts for a batch of mazes. Returns success mask, steps taken, paths (+ heatmaps)."""
    B, grid = len(mazes), mazes.shape[1]
    agents = starts.copy()
    done = (agents == exits).all(1)
    steps = np.zeros(B, dtype=np.int64)
    paths, heats = [agents.copy()], []
    for _ in range(max_steps):
        imgs = np.stack([render_array(m, a, e, cell) for m, a, e in zip(mazes, agents, exits)])
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(model.device)
        if return_attn:
            logits, attn = model(x, return_attn=True)
            heats.append(cls_heatmap(attention_rollout(attn), grid))
        else:
            logits = model(x)
        actions = logits.argmax(-1).cpu().numpy()
        new = step_agents(mazes, agents, actions)
        agents = np.where(done[:, None], agents, new)
        steps += ~done
        done |= (agents == exits).all(1)
        paths.append(agents.copy())
        if done.all():
            break
    return done, steps, np.stack(paths, 1), heats


def save_gif(maze, exit_pos, path, heats, cell, out_path: Path, success: bool) -> None:
    frames = []
    for t, heat in enumerate(heats):
        img = render_array(maze, path[t], exit_pos, cell)
        fig, ax = plt.subplots(figsize=(4, 4), dpi=100)
        ax.imshow(img)
        ax.imshow(np.kron(heat, np.ones((cell, cell))), cmap="inferno", alpha=0.5, vmin=0, vmax=1)
        trail = np.array(path[: t + 1]) * cell + cell / 2
        ax.plot(trail[:, 1], trail[:, 0], color="#58a6ff", lw=2, alpha=0.8)
        ax.set_title(f"step {t}" + (" (solved)" if success and t == len(heats) - 1 else ""), fontsize=10)
        ax.axis("off")
        fig.tight_layout(pad=0.2)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    frames[0].save(out_path, save_all=True, append_images=frames[1:], duration=[250] * (len(frames) - 1) + [1500], loop=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="outputs/checkpoints/last.ckpt")
    parser.add_argument("--num-eval", type=int, default=1000, help="held-out mazes for the solve rate")
    parser.add_argument("--num-gifs", type=int, default=4)
    parser.add_argument("--out", default="visuals")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    cfg = model.config
    data = np.load(cfg.data.npz_path)
    mazes_all, exits_all, samples = data["mazes"], data["exits"].astype(np.int64), data["samples"].astype(np.int64)
    _, val_idx = split_by_maze(cfg.data.npz_path, cfg.data.val_fraction, cfg.project.seed)
    val_mazes = np.unique(samples[val_idx, 0])

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(val_mazes, size=min(args.num_eval, len(val_mazes)), replace=False)
    starts = []
    for m in chosen:  # random start among that maze's free, non-exit cells
        cells = samples[samples[:, 0] == m][:, 1:3]
        starts.append(cells[rng.integers(len(cells))])
    starts = np.asarray(starts)
    cell = cfg.data.image_size // cfg.data.grid_size
    budget = 2 * cfg.data.grid_size**2  # far more than any shortest path

    successes, lengths = [], []
    for i in range(0, len(chosen), 256):
        sl = slice(i, i + 256)
        done, steps, _, _ = batched_rollouts(model, mazes_all[chosen[sl]], exits_all[chosen[sl]], starts[sl], cell, budget)
        successes.append(done)
        lengths.append(steps[done])
    successes = np.concatenate(successes)
    lengths = np.concatenate(lengths)
    print(f"Solve rate on {len(chosen)} held-out mazes: {successes.mean():.3f} "
          f"(mean steps when solved: {lengths.mean() if len(lengths) else float('nan'):.1f})")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    k = min(args.num_gifs, len(chosen))
    if k:
        done, steps, paths, heats = batched_rollouts(
            model, mazes_all[chosen[:k]], exits_all[chosen[:k]], starts[:k], cell, budget, return_attn=True
        )
        for j in range(k):
            n_frames = min(len(heats), int(steps[j]) + 1) if done[j] else len(heats)
            heat_j = [h[j] for h in heats[:n_frames]]
            name = f"rollout_{j + 1}_{'success' if done[j] else 'failure'}.gif"
            save_gif(mazes_all[chosen[j]], exits_all[chosen[j]], paths[j], heat_j, cell, out / name, bool(done[j]))
            print(f"  {name}")
    (out / "rollout_summary.json").write_text(json.dumps(
        {"num_mazes": int(len(chosen)), "solve_rate": float(successes.mean()),
         "mean_steps_solved": float(lengths.mean()) if len(lengths) else None}, indent=2))


if __name__ == "__main__":
    main()
