"""Post visuals for the looped solver.

    python -m scripts.render_looped --checkpoint outputs/looped/best.pt          # stills
    python -m scripts.render_looped --checkpoint outputs/looped/best.pt --video  # + wavefront.mp4

wavefront.mp4 / strip.png: one never-seen large maze, pass by pass. Orange cells already point
the optimal way to the exit; the orange region grows out from the exit as the model loops.
extrapolation.png: solve rate per maze size vs passes, from extrapolation.json (run
eval_extrapolation first). Every number drawn comes from that file or from the run itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image, ImageDraw

from looped.mazes import collate, fixed_set
from looped.metrics import cell_accuracy, solved, walk
from scripts.train_looped import load
from viz import theme as T
from viz.maze_art import draw_path, mark, maze_image

W, H = 1080, 1350
PAD = 64


def text(d, xy, s, size, color=T.TEXT, kind="sans", bold=False, anchor="la"):
    d.text(xy, s, font=T.font(size, kind, bold), fill=color, anchor=anchor)


def pick_maze(model, cfg, size: int, device, tries: int = 32):
    """The first test maze of this size the model solves, preferring a long path (it is a showcase,
    so say so: the caption reports the solve rate over the whole set)."""
    mazes = fixed_set(size, tries, cfg.eval.seed)
    longest = max(int(m.dist.max()) for m in mazes)
    n_loops = max(cfg.train.max_loops, int(np.ceil(cfg.eval.loops_per_cell * longest)))
    with torch.no_grad():
        pred = model(collate(mazes, cfg.data.cell_px)["image"].to(device), n_loops).argmax(-1).cpu().numpy()
    ok = [i for i, (m, p) in enumerate(zip(mazes, pred)) if solved(m, p)]
    pool = ok or list(range(len(mazes)))
    i = max(pool, key=lambda j: mazes[j].dist.max())
    return mazes[i], n_loops, bool(ok)


def trace(model, maze, n_loops: int, cell_px: int, device) -> list[tuple[int, np.ndarray]]:
    image = collate([maze], cell_px)["image"].to(device)
    return [(k, a[0].cpu().numpy()) for k, a in model.trace(image, n_loops, 1)]


def frame(maze, actions, k: int, n_loops: int, cfg, params: int, size: int, path=None, path_upto=None,
          glow=None, footer: str | None = None) -> Image.Image:
    im = Image.new("RGB", (W, H), T.BG)
    d = ImageDraw.Draw(im)
    train_max = max(cfg.data.train_sizes)
    text(d, (PAD, 56), f"Trained on {train_max}×{train_max}. Solving {size}×{size}.", 50, bold=True)
    text(d, (PAD, 130), f"looped transformer · {params:,} params · the same 2 blocks on every pass", 22, T.GRAY, "mono")
    px = (W - 2 * PAD) // maze.size
    board = maze_image(maze, actions, px, glow)
    if path is not None:
        draw_path(board, path, px, path_upto, T.TEXT)
    mark(board, maze.exit, px, T.TEXT)
    bx, by = (W - board.width) // 2, 190
    im.paste(board, (bx, by))
    y = by + board.height + 34
    acc = cell_accuracy(maze, actions) if actions is not None else 0.0
    text(d, (PAD, y), f"pass {k:>4} / {n_loops}", 28, T.TEXT, "mono")
    text(d, (W - PAD, y), f"cells pointing the right way  {acc:6.1%}", 28, T.ORANGE, "mono", anchor="ra")
    if footer:
        text(d, (PAD, y + 50), footer, 20, T.GRAY, "mono")
    return im


def video(model, cfg, size: int, device, out: Path, fps: int = 30) -> None:
    maze, n_loops, any_solved = pick_maze(model, cfg, size, device)
    states = trace(model, maze, n_loops, cfg.data.cell_px, device)
    params = sum(p.numel() for p in model.parameters())
    final = states[-1][1]
    path, ok = walk(maze, final, maze.farthest())
    # ~10 s of passes (several per frame on big mazes), then the walk from the farthest cell, then a hold
    per_frame = max(1, int(np.ceil(len(states) / (10 * fps))))
    shown = states[::per_frame] + ([states[-1]] if (len(states) - 1) % per_frame else [])
    writer = imageio_ffmpeg.write_frames(str(out / "wavefront.mp4"), (W, H), fps=fps, codec="libx264",
                                         pix_fmt_out="yuv420p", output_params=["-crf", "18", "-movflags", "+faststart"])
    writer.send(None)
    for k, a in shown:
        writer.send(frame(maze, a, k, n_loops, cfg, params, size).tobytes())
    note = (f"walk from the farthest cell: {len(path) - 1} steps, "
            f"{'reached the exit' if ok else 'did not reach the exit'}")
    walk_frames = 3 * fps
    for f in range(walk_frames):
        upto = int(round((len(path) - 1) * (f + 1) / walk_frames))
        writer.send(frame(maze, final, n_loops, n_loops, cfg, params, size, path, upto, footer=note).tobytes())
    for _ in range(2 * fps):
        writer.send(frame(maze, final, n_loops, n_loops, cfg, params, size, path, footer=note).tobytes())
    writer.close()
    print(f"wavefront.mp4: {size}x{size}, {n_loops} passes, path {len(path) - 1}, solved={ok} "
          f"(any of the first test mazes solved: {any_solved})")


def strip(model, cfg, size: int, device, out: Path, panels: int = 4) -> None:
    """A 2x2 grid of one maze at growing pass counts: the still version of the video."""
    maze, n_loops, _ = pick_maze(model, cfg, size, device)
    states = dict(trace(model, maze, n_loops, cfg.data.cell_px, device))
    accs = {k: cell_accuracy(maze, a) for k, a in states.items()}
    done = next((k for k in sorted(accs) if accs[k] == 1.0), n_loops)
    picks = [max(1, int(round(done * f))) for f in (0.15, 0.4, 0.7)] + [done]
    im = Image.new("RGB", (W, H), T.BG)
    d = ImageDraw.Draw(im)
    train_max = max(cfg.data.train_sizes)
    text(d, (PAD, 56), "More passes, more of the maze solved", 48, bold=True)
    text(d, (PAD, 128), f"one {size}×{size} test maze (training mazes were at most {train_max}×{train_max})",
         22, T.GRAY, "mono")
    cell = (W - 2 * PAD - 40) // 2
    px = cell // maze.size
    for i, k in enumerate(picks):
        r, c = divmod(i, 2)
        x, y = PAD + c * (cell + 40), 200 + r * (cell + 110)
        board = maze_image(maze, states[k], px)
        mark(board, maze.exit, px, T.TEXT)
        im.paste(board, (x, y))
        text(d, (x, y + board.height + 16), f"pass {k}", 24, T.TEXT, "mono")
        text(d, (x + board.width, y + board.height + 16), f"{accs[k]:.0%}", 24, T.ORANGE, "mono", anchor="ra")
    text(d, (PAD, H - 60), "orange: cell already points the shortest way to the exit (white ring)", 20, T.DIM, "mono")
    im.save(out / "strip.png")


def extrapolation_chart(report: dict, out: Path) -> None:
    """Final solve rate per size, train sizes in gray, never-seen sizes in orange."""
    im = Image.new("RGB", (W, H), T.BG)
    d = ImageDraw.Draw(im)
    tmax = max(report["train_sizes"])
    text(d, (PAD, 56), "Bigger mazes than it ever saw", 50, bold=True)
    text(d, (PAD, 130), f"solved = optimal path from the farthest cell · {report['mazes_per_size']} test mazes per size",
         22, T.GRAY, "mono")
    y = 230
    bar_w = W - 2 * PAD - 330
    for size, r in report["sizes"].items():
        n = int(size)
        seen = r["seen_in_training"]
        fin = r["final"]
        text(d, (PAD, y), f"{n}×{n}", 32, T.TEXT if not seen else T.GRAY, "mono", bold=True)
        text(d, (PAD, y + 44), "in training" if seen else "never seen", 18, T.DIM, "mono")
        x0 = PAD + 190
        d.rounded_rectangle([x0, y + 8, x0 + bar_w, y + 34], radius=13, fill=T.TRACK)
        if fin["solved"] > 0:
            d.rounded_rectangle([x0, y + 8, x0 + max(26, int(bar_w * fin["solved"])), y + 34], radius=13,
                                fill=T.GRAY if seen else T.ORANGE)
        text(d, (W - PAD, y + 4), f"{fin['solved']:.0%}", 32, T.TEXT, "mono", anchor="ra")
        text(d, (x0, y + 46), f"{r['passes']} passes · longest path {r['longest_path']} · "
             f"cells right {fin['cell_acc']:.1%}", 18, T.DIM, "mono")
        y += 140
    text(d, (PAD, H - 60), f"training mazes: {', '.join(f'{n}×{n}' for n in report['train_sizes'])} · up to {report['train_passes']} passes",
         20, T.DIM, "mono")
    im.save(out / "extrapolation.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/looped/best.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=41)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    model, cfg, _ = load(args.checkpoint, device)
    out = Path(args.checkpoint).parent
    strip(model, cfg, args.size, device, out)
    report_path = out / "extrapolation.json"
    if report_path.exists():
        extrapolation_chart(json.loads(report_path.read_text()), out)
    if args.video:
        video(model, cfg, args.size, device, out)
    print(f"wrote visuals to {out}")


if __name__ == "__main__":
    main()
