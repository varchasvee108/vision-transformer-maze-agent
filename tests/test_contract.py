from pathlib import Path

import pytest
import torch

from core.config import Config
from data.dataloader import MazeDataModule
from models.model import MazeTransformer


@pytest.mark.integration
def test_contract():
    config = Config.load("config/base.toml", ["data.batch_size=4", "data.num_workers=0"])
    if not Path(config.data.npz_path).exists():
        pytest.skip("dataset not generated")
    dm = MazeDataModule(config)
    dm.setup()
    batch = next(iter(dm.train_dataloader()))
    assert batch["image"].dtype == torch.uint8 and batch["image"].shape == (4, 3, 132, 132)
    assert batch["action"].dtype == torch.long and batch["policy"].shape == (4, 11, 11)
    model = MazeTransformer(config)
    loss = model.training_step(batch, 0)
    assert torch.isfinite(loss)
