"""Predict the next action for a single maze image (white floor, black walls, green exit, red agent).

    python -m scripts.infer --image_path test_maze.png --checkpoint_path outputs/checkpoints/last.ckpt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.generator import ACTION_NAMES
from models.model import MazeTransformer


def load_model(checkpoint_path: str | Path, device: str | None = None) -> MazeTransformer:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = MazeTransformer.load_from_checkpoint(checkpoint_path, map_location=device)
    return model.eval().to(device)


@torch.no_grad()
def run_inference(image_path: str | Path, checkpoint_path: str | Path) -> tuple[int, np.ndarray]:
    model = load_model(checkpoint_path)
    size = model.config.data.image_size
    img = Image.open(image_path).convert("RGB")
    if img.size != (size, size):  # nearest keeps colours exact (bilinear would blend cells)
        img = img.resize((size, size), Image.NEAREST)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).unsqueeze(0).to(model.device)
    probs = torch.softmax(model(x).float(), dim=-1)[0].cpu().numpy()
    return int(probs.argmax()), probs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    args = parser.parse_args()
    pred, probs = run_inference(args.image_path, args.checkpoint_path)
    dist = ", ".join(f"{ACTION_NAMES[i]}={p:.2f}" for i, p in enumerate(probs))
    print(f"Predicted action: {pred} ({ACTION_NAMES[pred]})  [{dist}]")


if __name__ == "__main__":
    main()
