
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _validate_indices(
    indices: NDArray[Any],
    n_samples: int,
) -> NDArray[np.int64]:
    """Validate row indices before selecting samples."""

    indices = np.asarray(indices)

    if indices.ndim != 1:
        raise ValueError("Indices must be a one-dimensional array.")

    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("Indices must contain integers.")

    if np.any(indices < 0) or np.any(indices >= n_samples):
        raise IndexError("Indices contain values outside the dataset.")

    return indices.astype(np.int64, copy=False)


def assemble_features(
    x_num: NDArray[Any],
    x_cat: NDArray[Any],
    x_bin: NDArray[Any],
    indices: NDArray[Any],
) -> NDArray[Any]:
    """
    Assemble model features using the original baseline feature order.

    Order:
        1. Numerical features
        2. Categorical features converted to float32
        3. Binary features

    Metadata is intentionally excluded.
    """

    arrays = {
        "x_num": np.asarray(x_num),
        "x_cat": np.asarray(x_cat),
        "x_bin": np.asarray(x_bin),
    }

    for name, array in arrays.items():
        if array.ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")

    n_samples = arrays["x_num"].shape[0]

    if any(array.shape[0] != n_samples for array in arrays.values()):
        raise ValueError("Feature arrays must have the same row count.")

    if arrays["x_num"].shape[1] != 221:
        raise ValueError("Expected exactly 221 numerical features.")

    if arrays["x_cat"].shape[1] != 1:
        raise ValueError("Expected exactly 1 categorical feature.")

    if arrays["x_bin"].shape[1] != 1:
        raise ValueError("Expected exactly 1 binary feature.")

    indices = _validate_indices(indices, n_samples)

    return np.concatenate(
        [
            arrays["x_num"][indices],
            arrays["x_cat"][indices].astype(np.float32),
            arrays["x_bin"][indices],
        ],
        axis=1,
    )


def assemble_target(
    y: NDArray[Any],
    indices: NDArray[Any],
) -> NDArray[Any]:
    """Select target values corresponding to the requested rows."""

    y = np.asarray(y)

    if y.ndim != 1:
        raise ValueError("Target must be a one-dimensional array.")

    indices = _validate_indices(indices, len(y))

    return y[indices]
