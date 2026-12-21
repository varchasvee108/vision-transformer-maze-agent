"""Configuration of the looped solver, loaded from TOML with ``section.key=value`` overrides."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from core.config import apply_override


@dataclass
class DataConfig:
    train_sizes: tuple[int, ...] = (9, 11, 13, 15)  # odd grid sizes; one size per batch
    cell_px: int = 8  # pixels per maze cell in the rendered image (= the patch size)
    batch_size: int = 32
    num_workers: int = 4
    val_size: int = 15
    val_mazes: int = 256


@dataclass
class ModelConfig:
    dim: int = 128
    heads: int = 4
    blocks_per_loop: int = 2  # weight-tied: the same blocks run on every pass
    mlp_ratio: float = 2.0


@dataclass
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 0.01
    max_steps: int = 15_000
    warmup_steps: int = 500
    max_loops: int = 64  # passes used on training-size mazes
    grad_loops: int = 24  # at most this many passes are backpropagated (progressive loss)
    eval_interval: int = 500
    log_interval: int = 50
    bf16: bool = True


@dataclass
class EvalConfig:
    sizes: tuple[int, ...] = (9, 15, 21, 31, 41, 61)
    mazes_per_size: int = 128
    loops_per_cell: float = 0.75  # pass budget = this x the longest path in the test set
    seed: int = 20_000


@dataclass
class LoopedConfig:
    seed: int = 1008
    out_dir: str = "outputs/looped"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def __post_init__(self) -> None:
        sizes = (*self.data.train_sizes, self.data.val_size, *self.eval.sizes)
        if any(s % 2 == 0 or s < 5 for s in sizes):
            raise ValueError(f"maze sizes must be odd and >= 5, got {sizes}")
        if self.model.dim % self.model.heads:
            raise ValueError("model.dim must be divisible by model.heads")
        if self.train.grad_loops > self.train.max_loops:
            raise ValueError("train.grad_loops must be <= train.max_loops")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "LoopedConfig":
        raw = dict(raw)
        kwargs = {}
        for f in fields(cls):
            if f.name not in raw:
                continue
            value = raw.pop(f.name)
            if isinstance(value, dict):
                section = {"data": DataConfig, "model": ModelConfig, "train": TrainConfig, "eval": EvalConfig}[f.name]
                known = {g.name for g in fields(section)}
                if set(value) - known:
                    raise ValueError(f"Unknown keys in [{f.name}]: {sorted(set(value) - known)}")
                value = section(**{k: tuple(v) if isinstance(v, list) else v for k, v in value.items()})
            kwargs[f.name] = value
        if raw:
            raise ValueError(f"Unknown config keys: {sorted(raw)}")
        return cls(**kwargs)

    @classmethod
    def load(cls, path: str | Path = "config/looped.toml", overrides: list[str] | None = None) -> "LoopedConfig":
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        for item in overrides or []:
            apply_override(raw, item)
        return cls.from_dict(raw)
