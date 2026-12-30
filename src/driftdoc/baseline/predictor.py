from typing import Any

import numpy as np
from numpy.typing import NDArray


def predict(
    model: Any,
    features: NDArray[Any],
) -> NDArray[np.float64]:
    """
    Generate predictions using the existing baseline model.

    NaN values are passed to the model because the configured
    HistGradientBoosting baseline supports missing values.

    Infinite values are rejected before prediction.
    The function does not train or modify the model.
    """

    if not callable(getattr(model, "predict", None)):
        raise TypeError("Model must provide a callable predict() method.")

    features = np.asarray(features)

    if features.ndim != 2:
        raise ValueError("Features must be a 2D array.")

    if features.shape[1] != 223:
        raise ValueError("Expected exactly 223 model features.")

    if features.shape[0] == 0:
        raise ValueError("Features must contain at least one sample.")

    if not np.issubdtype(features.dtype, np.number):
        raise TypeError("Features must contain numeric values.")

    if np.isinf(features).any():
        raise ValueError("Features contain infinite values.")

    predictions = np.asarray(model.predict(features))

    if predictions.ndim != 1:
        raise ValueError("Model predictions must be one-dimensional.")

    if len(predictions) != len(features):
        raise ValueError("Prediction count does not match input samples.")

    if not np.isfinite(predictions).all():
        raise ValueError("Model generated non-finite predictions.")

    return predictions.astype(np.float64, copy=False)
