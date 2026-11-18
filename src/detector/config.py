"""Typed configuration loaded from YAML, with `section.key=value` overrides."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    path: str = "data/processed/dataset.csv"
    text_col: str = "text"
    label_col: str = "label"
    group_col: str | None = "group"
    split_col: str | None = "split"
    normalize: str | None = None   # "transcript" for YouTube captions (see detector/text.py)
    min_words: int = 50
    val_size: float = 0.1
    test_size: float = 0.1
    holdout_col: str | None = "generator"
    holdout_values: list = field(default_factory=list)


@dataclass
class ModelConfig:
    name: str = "answerdotai/ModernBERT-base"
    max_len: int = 512


@dataclass
class TrainConfig:
    output_dir: str = "runs/default"
    epochs: int = 3
    lr: float = 2e-5
    batch_size: int = 16
    grad_accum: int = 1
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    class_weighting: bool = True
    early_stopping_patience: int = 1
    seed: int = 42


@dataclass
class EvalConfig:
    target_fpr: float = 0.01
    breakdown_by: list = field(default_factory=lambda: ["generator", "domain"])


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)


_SECTIONS = {"data": DataConfig, "model": ModelConfig, "train": TrainConfig, "eval": EvalConfig}


def _build(section: str, values: dict):
    cls = _SECTIONS[section]
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section}]: {sorted(unknown)}. Valid: {sorted(known)}")
    return cls(**{k: _coerce(getattr(cls(), k), v) for k, v in values.items()})


def _coerce(default, value):
    """YAML 1.1 reads '3e-5' (no dot) as a string; cast to the field's type."""
    if isinstance(default, bool) or default is None or value is None:
        return value
    if isinstance(default, float) and isinstance(value, (str, int)):
        return float(value)
    if isinstance(default, int) and isinstance(value, str):
        return int(value)
    return value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load YAML (missing keys fall back to defaults), then apply overrides
    of the form 'section.key=value'. Values are parsed as YAML, so
    'train.lr=3e-5' gives a float and 'data.holdout_values=[a,b]' a list."""
    raw: dict = {}
    if path:
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    for item in overrides or []:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"Override must look like section.key=value, got: {item!r}")
        key, value = item.split("=", 1)
        section, name = key.split(".", 1)
        raw.setdefault(section, {})[name] = yaml.safe_load(value)

    unknown_sections = set(raw) - set(_SECTIONS)
    if unknown_sections:
        raise ValueError(f"Unknown config section(s): {sorted(unknown_sections)}")
    return Config(**{s: _build(s, raw.get(s) or {}) for s in _SECTIONS})


def save_config(cfg: Config, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(asdict(cfg), f, sort_keys=False)
