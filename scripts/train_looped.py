"""Train the looped solver on small mazes.

    python -m scripts.train_looped
    python -m scripts.train_looped train.max_steps=2000 data.num_workers=0

Progressive loss (Bansal et al., 2022, "End-to-end Algorithm Synthesis with Recurrent Networks"):
each step runs a random number of passes without gradients, then up to ``grad_loops`` passes with
gradients, and scores the result. The model learns to improve any partial state, not to hit a
fixed pass count, which is what lets it keep going far past its training budget.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.generator import IGNORE
from looped.config import LoopedConfig
from looped.mazes import MazeStream, collate, fixed_set
from looped.metrics import cell_accuracy, solved
from looped.model import LoopedSolver


def build_model(cfg: LoopedConfig) -> LoopedSolver:
    m = cfg.model
    return LoopedSolver(m.dim, m.heads, m.blocks_per_loop, m.mlp_ratio, cfg.data.cell_px)


@torch.no_grad()
def evaluate(model: LoopedSolver, mazes, n_loops: int, cell_px: int, device, batch: int = 64) -> dict:
    model.eval()
    acc, ok = [], []
    for i in range(0, len(mazes), batch):
        chunk = mazes[i:i + batch]
        pred = model(collate(chunk, cell_px)["image"].to(device), n_loops).argmax(-1).cpu().numpy()
        for m, p in zip(chunk, pred):
            acc.append(cell_accuracy(m, p))
            ok.append(solved(m, p))
    model.train()
    return {"cell_acc": float(np.mean(acc)), "solved": float(np.mean(ok))}


def save(path: Path, model: LoopedSolver, cfg: LoopedConfig, extra: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "config": cfg.to_dict(), **extra}, path)


def load(path: str | Path, device="cpu") -> tuple[LoopedSolver, LoopedConfig, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = LoopedConfig.from_dict(ckpt["config"])
    model = build_model(cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg, ckpt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/looped.toml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()
    cfg = LoopedConfig.load(args.config, args.overrides)
    tc, dc = cfg.train, cfg.data
    device = torch.device(args.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters; training on sizes {dc.train_sizes}")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tc.lr, betas=(0.9, 0.98))

    def lr_at(step: int) -> float:
        if step < tc.warmup_steps:
            return (step + 1) / tc.warmup_steps
        t = (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * t))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    stream = DataLoader(MazeStream(dc.train_sizes, dc.batch_size, dc.cell_px, cfg.seed), batch_size=None,
                        num_workers=dc.num_workers, persistent_workers=dc.num_workers > 0)
    val = fixed_set(dc.val_size, dc.val_mazes, cfg.eval.seed + 1)  # never the test sets' seed
    amp = torch.autocast(device.type, dtype=torch.bfloat16, enabled=tc.bf16 and device.type == "cuda")

    history, best, t0, running = [], -1.0, time.time(), []
    for step, batch in enumerate(stream, start=1):
        image, target = batch["image"].to(device, non_blocking=True), batch["policy"].to(device)
        total = int(rng.integers(1, tc.max_loops + 1))
        k = int(rng.integers(1, min(tc.grad_loops, total) + 1))
        with amp:
            inp = model.encode(image)
            with torch.no_grad():
                state = model.loop(inp.detach(), total - k)
            logits = model.logits(model.loop(inp, k, state.detach(), grad_checkpoint=True))
            loss = F.cross_entropy(logits.float().flatten(0, 2), target.flatten(), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())

        if step % tc.log_interval == 0:
            print(f"step {step:6d}  loss {np.mean(running[-tc.log_interval:]):.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  ({time.time() - t0:.0f}s)", flush=True)
        if step % tc.eval_interval == 0 or step == tc.max_steps:
            with amp:
                res = evaluate(model, val, tc.max_loops, dc.cell_px, device)
            history.append({"step": step, "loss": float(np.mean(running)), **res})
            running = []
            score = res["solved"] + res["cell_acc"] * 1e-3
            mark = ""
            if score > best:
                best, mark = score, "  *"
                save(out / "best.pt", model, cfg, {"step": step, "val": res})
            save(out / "last.pt", model, cfg, {"step": step, "val": res})
            (out / "history.json").write_text(json.dumps(history, indent=2))
            print(f"  val {dc.val_size}x{dc.val_size} @ {tc.max_loops} passes: solved {res['solved']:.1%}  "
                  f"cells {res['cell_acc']:.2%}{mark}", flush=True)
        if step >= tc.max_steps:
            break


if __name__ == "__main__":
    main()
