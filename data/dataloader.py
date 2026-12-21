from __future__ import annotations

from pathlib import Path

import lightning as L
from torch.utils.data import DataLoader

from core.config import Config
from maze_dataset.dataset import MazeVisionDataset, split_by_maze


class MazeDataModule(L.LightningDataModule):
    """Train / val split by *maze* (validation mazes are never seen during training)."""

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.npz_path = Path(config.data.npz_path)

    def setup(self, stage: str | None = None) -> None:
        if not self.npz_path.exists():
            raise FileNotFoundError(f"{self.npz_path} not found; run `make generate-data`")
        d = self.config.data
        train_idx, val_idx = split_by_maze(self.npz_path, d.val_fraction, self.config.project.seed)
        self.train_dataset = MazeVisionDataset(self.npz_path, d.image_size, augment=d.augment,
                                               sample_indices=train_idx, seed=self.config.project.seed)
        self.val_dataset = MazeVisionDataset(self.npz_path, d.image_size, augment=False, sample_indices=val_idx)

    def _loader(self, ds, shuffle: bool) -> DataLoader:
        workers = self.config.data.num_workers
        return DataLoader(
            ds,
            batch_size=self.config.data.batch_size,
            shuffle=shuffle,
            drop_last=shuffle,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)
