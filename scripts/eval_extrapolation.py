"""Solve rate and cell accuracy at every maze size, as a function of the number of passes.

    python -m scripts.eval_extrapolation --checkpoint outputs/looped/best.pt

Test mazes come from a fixed seed (config eval.seed) that training never uses. Sizes above the
largest training size were never seen. Writes outputs/looped/extrapolation.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from looped.mazes import collate, fixed_set
from looped.metrics import cell_accuracy, perfect, solved
from scripts.train_looped import load


def curve(model, mazes, n_loops: int, every: int, cell_px: int, device, batch: int) -> list[dict]:
    """Metrics after every ``every`` passes, averaged over the mazes."""
    sums: dict[int, np.ndarray] = {}
    for i in range(0, len(mazes), batch):
        chunk = mazes[i:i + batch]
        image = collate(chunk, cell_px)["image"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for k, pred in model.trace(image, n_loops, every):
                p = pred.cpu().numpy()
                row = np.array([[cell_accuracy(m, a), solved(m, a), perfect(m, a)] for m, a in zip(chunk, p)])
                sums[k] = sums.get(k, 0) + row.sum(0)
    return [{"passes": k, "cell_acc": float(v[0] / len(mazes)), "solved": float(v[1] / len(mazes)),
             "perfect": float(v[2] / len(mazes))} for k, v in sorted(sums.items())]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="outputs/looped/best.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sizes", default=None, help="comma-separated, default: config eval.sizes")
    parser.add_argument("--mazes", type=int, default=None)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    device = torch.device(args.device)
    model, cfg, ckpt = load(args.checkpoint, device)
    ec = cfg.eval
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else list(ec.sizes)
    count = args.mazes or ec.mazes_per_size
    train_max = max(cfg.data.train_sizes)

    report = {"checkpoint_step": ckpt.get("step"), "train_sizes": list(cfg.data.train_sizes),
              "train_passes": cfg.train.max_loops, "mazes_per_size": count, "sizes": {}}
    for n in sizes:
        t0 = time.time()
        mazes = fixed_set(n, count, ec.seed)
        longest = int(max(m.dist.max() for m in mazes))
        n_loops = max(cfg.train.max_loops, int(np.ceil(ec.loops_per_cell * longest)))
        every = max(1, n_loops // 60)
        rows = curve(model, mazes, n_loops, every, cfg.data.cell_px, device, args.batch)
        best = max(rows, key=lambda r: (r["solved"], r["cell_acc"]))
        final = rows[-1]
        report["sizes"][str(n)] = {"seen_in_training": n <= train_max, "longest_path": longest,
                                   "passes": n_loops, "final": final, "best": best, "curve": rows}
        print(f"{n:3d}x{n:<3d} {'train' if n <= train_max else 'NEW  '}  longest path {longest:4d}  "
              f"{n_loops:4d} passes  solved {final['solved']:6.1%}  perfect {final['perfect']:6.1%}  "
              f"cells {final['cell_acc']:6.2%}   (best solved {best['solved']:.1%} at {best['passes']})  "
              f"{time.time() - t0:.0f}s", flush=True)

    out = Path(args.checkpoint).parent / "extrapolation.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
