"""Train the maze policy transformer.

    python -m scripts.train --config config/base.toml
    python -m scripts.train training.max_steps=20000 data.batch_size=256
    python -m scripts.train --ckpt_path outputs/checkpoints/last.ckpt     # resume
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint

from core.config import Config
from data.dataloader import MazeDataModule
from models.model import MazeTransformer


def resolve_precision(precision: str) -> str:
    if precision != "auto":
        return precision
    if not torch.cuda.is_available():
        return "32"
    return "bf16-mixed" if torch.cuda.get_device_capability()[0] >= 8 else "16-mixed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/base.toml")
    parser.add_argument("--ckpt_path", default=None, help="checkpoint to resume from ('last' = latest)")
    parser.add_argument("overrides", nargs="*", help="section.key=value")
    args = parser.parse_args()

    config = Config.load(args.config, args.overrides)
    L.seed_everything(config.project.seed, workers=True)
    torch.set_float32_matmul_precision("high")

    out_dir = Path(config.logging.save_dir)
    ckpt_dir = out_dir / "checkpoints"
    logger = False
    if config.logging.use_wandb:
        try:
            from lightning.pytorch.loggers import WandbLogger

            logger = WandbLogger(project=config.logging.project_name, name=config.project.experiment_name,
                                 save_dir=str(out_dir / "wandb"))
        except Exception as exc:
            print(f"[train] wandb disabled: {exc}")
    if logger is False:
        from lightning.pytorch.loggers import CSVLogger

        logger = CSVLogger(save_dir=str(out_dir), name="logs")

    t = config.training
    trainer = L.Trainer(
        max_steps=t.max_steps,
        val_check_interval=t.eval_interval,
        check_val_every_n_epoch=None,  # validate every `eval_interval` steps across epochs
        limit_val_batches=t.limit_val_batches,
        precision=resolve_precision(t.precision),
        gradient_clip_val=t.gradient_clipping,
        accelerator="auto",
        logger=logger,
        log_every_n_steps=t.log_interval,
        callbacks=[
            ModelCheckpoint(dirpath=ckpt_dir, filename="maze-{step}-{val_acc:.4f}", monitor="val_acc",
                            mode="max", save_top_k=1, save_last=True),
            LearningRateMonitor(logging_interval="step"),
        ],
    )

    ckpt_path = args.ckpt_path
    if ckpt_path == "last":
        ckpt_path = str(ckpt_dir / "last.ckpt") if (ckpt_dir / "last.ckpt").exists() else None
    trainer.fit(MazeTransformer(config), datamodule=MazeDataModule(config), ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
