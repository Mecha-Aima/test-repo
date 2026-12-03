"""End-to-end tests for training, persistence, and inference."""

import json
from pathlib import Path

import pytest

from src.config import DatasetConfig, ModelConfig, OutputConfig, TrainConfig
from src.predict import predict_sample
from src.train import run_training


def test_training_and_prediction_roundtrip(tmp_path: Path) -> None:
    config = TrainConfig(
        dataset=DatasetConfig(test_size=0.2, random_state=42),
        model=ModelConfig(max_iter=200, c_value=1.0, random_state=42),
        output=OutputConfig(
            artifacts_dir=str(tmp_path),
            model_filename="model.joblib",
            metrics_filename="metrics.json",
        ),
    )

    metrics = run_training(config)
    assert metrics["accuracy"] >= 0.85
    assert metrics["f1_macro"] >= 0.85
    assert metrics["num_test_samples"] == 30

    model_file = tmp_path / "model.joblib"
    metrics_file = tmp_path / "metrics.json"
    assert model_file.exists()
    assert metrics_file.exists()

    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved_metrics["accuracy"] == metrics["accuracy"]

    prediction = predict_sample(model_file, [5.1, 3.5, 1.4, 0.2])
    assert prediction["predicted_class_name"] == "setosa"
    assert sum(prediction["probabilities"].values()) == pytest.approx(1.0, abs=1e-2)


def test_predict_sample_rejects_wrong_feature_count(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Expected 4 features"):
        predict_sample(tmp_path / "missing.joblib", [1.0, 2.0])
