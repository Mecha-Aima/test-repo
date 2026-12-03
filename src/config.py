"""Configuration loader for training and inference."""

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    test_size: float = 0.2
    random_state: int = 42


@dataclass(frozen=True)
class ModelConfig:
    max_iter: int = 200
    c_value: float = 1.0
    random_state: int = 42


@dataclass(frozen=True)
class OutputConfig:
    artifacts_dir: str = "artifacts"
    model_filename: str = "model.joblib"
    metrics_filename: str = "metrics.json"


@dataclass(frozen=True)
class TrainConfig:
    dataset: DatasetConfig
    model: ModelConfig
    output: OutputConfig


def load_config(path: Union[str, Path]) -> TrainConfig:
    """Load and parse a YAML training configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return TrainConfig(
        dataset=DatasetConfig(**raw.get("dataset", {})),
        model=ModelConfig(**raw.get("model", {})),
        output=OutputConfig(**raw.get("output", {})),
    )
