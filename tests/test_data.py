"""Tests for dataset loading and config parsing."""

from pathlib import Path

from src.config import load_config
from src.data import load_iris_split


def test_load_iris_split_shapes() -> None:
    split = load_iris_split(test_size=0.2, random_state=42)
    assert split.x_train.shape == (120, 4)
    assert split.x_test.shape == (30, 4)
    assert split.y_train.shape == (120,)
    assert split.y_test.shape == (30,)
    assert len(split.feature_names) == 4
    assert len(split.target_names) == 3


def test_load_config_from_repo() -> None:
    config = load_config(Path("configs/train_config.yaml"))
    assert 0.0 < config.dataset.test_size < 1.0
    assert config.model.max_iter > 0
    assert config.output.model_filename.endswith(".joblib")
