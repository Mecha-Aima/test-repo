"""Training entrypoint for the trivial Iris classifier."""

import argparse
import json
from pathlib import Path
from typing import Dict

from src.config import TrainConfig, load_config
from src.data import load_iris_split
from src.model import build_pipeline, evaluate_model, save_artifact


def run_training(config: TrainConfig) -> Dict[str, float]:
    """Train the model, evaluate it, and save model + metrics artifacts."""
    split = load_iris_split(
        test_size=config.dataset.test_size,
        random_state=config.dataset.random_state,
    )

    pipeline = build_pipeline(config.model)
    pipeline.fit(split.x_train, split.y_train)

    metrics = evaluate_model(pipeline, split.x_test, split.y_test)

    artifacts_dir = Path(config.output.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / config.output.model_filename
    save_artifact(
        {
            "pipeline": pipeline,
            "feature_names": split.feature_names,
            "target_names": split.target_names,
        },
        model_path,
    )

    metrics_path = artifacts_dir / config.output.metrics_filename
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(f"Saved model to {model_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Evaluation metrics: {json.dumps(metrics)}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Iris ML classifier.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to the YAML training configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    run_training(config)


if __name__ == "__main__":
    main()
