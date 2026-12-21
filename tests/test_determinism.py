import lightning as L
import torch

from core.config import Config
from models.model import MazeTransformer


def test_determinism():
    config = Config.load("config/base.toml", ["model.num_layers=2", "model.n_embd=64", "model.num_heads=4"])
    x = torch.randn(1, 3, 132, 132)

    def run():
        L.seed_everything(88)
        model = MazeTransformer(config).eval()
        with torch.no_grad():
            return model(x)

    assert torch.allclose(run(), run(), atol=1e-6)
