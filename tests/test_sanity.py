import pytest
import torch
import torch.nn.functional as F

from core.config import Config
from models.model import MazeTransformer


@pytest.mark.slow
def test_overfits_single_batch():
    config = Config.load("config/base.toml", ["model.num_layers=2", "model.n_embd=64", "model.num_heads=4"])
    model = MazeTransformer(config).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    img = torch.randint(0, 256, (4, 3, 132, 132), dtype=torch.uint8)
    target = torch.tensor([0, 1, 2, 3])
    first = None
    for _ in range(150):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(img), target)
        first = first if first is not None else loss.item()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05 * first
