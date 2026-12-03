"""Model factory, persistence, and evaluation helpers."""

from pathlib import Path
from typing import Any, Dict, Union

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import ModelConfig


def build_pipeline(config: ModelConfig) -> Pipeline:
    """Build a scikit-learn preprocessing + classification pipeline."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=config.c_value,
                    max_iter=config.max_iter,
                    random_state=config.random_state,
                ),
            ),
        ]
    )


def evaluate_model(model: Pipeline, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    """Compute basic classification metrics on the test split."""
    y_pred = model.predict(x_test)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "num_test_samples": int(len(y_test)),
    }


def save_artifact(bundle: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Persist trained model bundle to disk with joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    return out_path


def load_artifact(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a persisted model bundle from disk."""
    return joblib.load(Path(path))
