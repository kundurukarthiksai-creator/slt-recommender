"""Prediction and evaluation metrics for observed ratings."""
import numpy as np


def rmse(actual, predicted, clip: bool = True) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or not actual.size:
        raise ValueError("Actual and predicted values must have the same nonempty shape.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must contain only finite numbers.")
    if clip:
        predicted = np.clip(predicted, 1.0, 5.0)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))
