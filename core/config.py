"""Validated dataclass configuration loaded from TOML (with ``section.key=value`` overrides)."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ProjectConfig:
    name: str = "maze-world-model"
    version: str = "0.2.0"
    experiment_name: str = "base"
    seed: int = 1008


@dataclass
class DataConfig:
    npz_path: str = "data/maze_data.npz"
    grid_size: int = 11
    num_mazes: int = 10_000  # used by `make generate-data`
    image_size: int = 132
    val_fraction: float = 0.1
    batch_size: int = 128
    num_workers: int = 4
    augment: bool = True  # random rotation / flip of the maze (8 symmetries)


@dataclass
class ModelConfig:
    num_layers: int = 8
    n_embd: int = 256
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    patch_size: int = 12  # must equal one maze cell: image_size / grid_size
    dense_loss_weight: float = 1.0  # auxiliary per-cell policy supervision


@dataclass
class TrainingConfig:
    lr: float = 5e-4
    max_steps: int = 40_000
    warmup_steps: int = 1_000
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.05
    gradient_clipping: float = 1.0
    eval_interval: int = 1_000
    log_interval: int = 50
    limit_val_batches: float = 0.25
    precision: str = "auto"  # auto | bf16-mixed | 16-mixed | 32
    label_smoothing: float = 0.0


@dataclass
class LoggingConfig:
    use_wandb: bool = True
    project_name: str = "maze-world-model"
    save_dir: str = "outputs"


@dataclass
class Config:
    project: ProjectConfig = field(default_factory=ProjectConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    def __post_init__(self) -> None:
        d, m = self.data, self.model
        if d.grid_size % 2 == 0:
            raise ValueError("grid_size must be odd (DFS maze carving)")
        if d.image_size % d.grid_size:
            raise ValueError("image_size must be a multiple of grid_size")
        if d.image_size // d.grid_size != m.patch_size:
            raise ValueError(
                f"patch_size ({m.patch_size}) must equal the cell size ({d.image_size // d.grid_size} px) "
                "so that every token is exactly one maze cell"
            )
        if m.n_embd % m.num_heads:
            raise ValueError("n_embd must be divisible by num_heads")
        if not 0 < d.val_fraction < 1:
            raise ValueError("val_fraction must be in (0, 1)")

    @property
    def grid(self) -> int:
        return self.data.grid_size

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "Config":
        sections = {f.name: f.type for f in fields(cls)}
        kwargs = {}
        for name, section_cls in (
            ("project", ProjectConfig), ("data", DataConfig), ("model", ModelConfig),
            ("training", TrainingConfig), ("logging", LoggingConfig),
        ):
            values = dict(raw.get(name, {}))
            known = {f.name for f in fields(section_cls)}
            unknown = set(values) - known
            if unknown:
                raise ValueError(f"Unknown keys in [{name}]: {sorted(unknown)}")
            if "betas" in values:
                values["betas"] = tuple(values["betas"])
            kwargs[name] = section_cls(**values)
        unknown_sections = set(raw) - set(sections)
        if unknown_sections:
            raise ValueError(f"Unknown config sections: {sorted(unknown_sections)}")
        return cls(**kwargs)

    @classmethod
    def load(cls, config_path: str | Path = "config/base.toml", overrides: list[str] | None = None) -> "Config":
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found at {path}")
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        for item in overrides or []:
            apply_override(raw, item)
        return cls.from_dict(raw)


def _parse_value(text: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def apply_override(raw: dict, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override must look like section.key=value, got {item!r}")
    key, value = item.split("=", 1)
    *parents, leaf = key.strip().split(".")
    node = raw
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = _parse_value(value.strip())
