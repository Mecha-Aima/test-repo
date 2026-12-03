"""Dataset loading and splitting utilities."""

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class DatasetSplit:
    x_train: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]
    target_names: List[str]


def load_iris_split(test_size: float = 0.2, random_state: int = 42) -> DatasetSplit:
    """Load the built-in Iris dataset and return a stratified train/test split."""
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=test_size,
        random_state=random_state,
        stratify=iris.target,
    )
    return DatasetSplit(
        x_train=x_train,
        x_test=x_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=list(iris.feature_names),
        target_names=list(iris.target_names),
    )
