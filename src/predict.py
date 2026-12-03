"""Inference entrypoint for the trained Iris classifier."""

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence, Union

import numpy as np

from src.model import load_artifact


def predict_sample(model_path: Union[str, Path], features: Sequence[float]) -> Dict[str, object]:
    """Run prediction on a single 4-feature Iris observation."""
    if len(features) != 4:
        raise ValueError(f"Expected 4 features, got {len(features)}.")

    bundle = load_artifact(model_path)
    pipeline = bundle["pipeline"]
    target_names = bundle["target_names"]

    x_input = np.array([features], dtype=float)
    pred_index = int(pipeline.predict(x_input)[0])
    probabilities = pipeline.predict_proba(x_input)[0]

    return {
        "predicted_class_index": pred_index,
        "predicted_class_name": str(target_names[pred_index]),
        "probabilities": {
            str(name): round(float(prob), 4)
            for name, prob in zip(target_names, probabilities)
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with the trained Iris model.")
    parser.add_argument(
        "--model",
        type=str,
        default="artifacts/model.joblib",
        help="Path to the saved model.joblib artifact.",
    )
    parser.add_argument(
        "--features",
        type=float,
        nargs=4,
        required=True,
        metavar=("SEPAL_LEN", "SEPAL_WID", "PETAL_LEN", "PETAL_WID"),
        help="Four numeric Iris feature values.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_sample(args.model, args.features)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
