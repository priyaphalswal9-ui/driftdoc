
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


N_NUMERIC_FEATURES = 221
CATEGORICAL_INDEX = 221
BINARY_INDEX = 222
N_FEATURES = 223


@dataclass(frozen=True)
class FaultInjectionResult:
    """Injected feature matrix and exact intervention ground truth."""

    features: np.ndarray
    affected_mask: np.ndarray
    scenario: str
    metadata: dict[str, Any]


def _validate_features(features: np.ndarray) -> np.ndarray:
    """Validate and copy an assembled DriftDoc feature matrix."""

    X = np.asarray(features)

    if X.ndim != 2:
        raise ValueError("features must be a 2D array.")

    if X.shape[0] == 0:
        raise ValueError("features must contain at least one row.")

    if X.shape[1] != N_FEATURES:
        raise ValueError(
            f"Expected {N_FEATURES} features, got {X.shape[1]}."
        )

    if not np.issubdtype(X.dtype, np.number):
        raise TypeError("features must contain numeric values.")

    if np.isinf(X).any():
        raise ValueError("features must not contain infinite values.")

    return X.astype(np.float64, copy=True)


def _validate_reference(reference_features: np.ndarray) -> np.ndarray:
    reference = _validate_features(reference_features)

    if reference.shape[0] < 2:
        raise ValueError("Reference data must contain at least two rows.")

    return reference


def clean_control(features: np.ndarray) -> FaultInjectionResult:
    """Return an unchanged control dataset."""

    X = _validate_features(features)

    return FaultInjectionResult(
        features=X,
        affected_mask=np.zeros(X.shape, dtype=bool),
        scenario="clean_control",
        metadata={
            "injected": False,
            "affected_cells": 0,
            "affected_rows": 0,
            "affected_features": [],
        },
    )


def inject_missingness(
    features: np.ndarray,
    feature_indices: tuple[int, ...] = (10, 50, 150),
    missing_rate: float = 0.30,
    seed: int = 42,
) -> FaultInjectionResult:
    """
    Randomly inject NaNs into selected numerical features.

    missing_rate is the probability of replacing each currently
    observed selected-feature value with NaN.
    """

    X = _validate_features(features)

    if not 0.0 < missing_rate <= 1.0:
        raise ValueError("missing_rate must be in (0, 1].")

    indices = tuple(feature_indices)

    if not indices:
        raise ValueError("At least one feature index is required.")

    if len(set(indices)) != len(indices):
        raise ValueError("Feature indices must be unique.")

    if any(
        not isinstance(i, (int, np.integer))
        or isinstance(i, (bool, np.bool_))
        or i < 0
        or i >= N_NUMERIC_FEATURES
        for i in indices
    ):
        raise ValueError("Missingness injection supports numeric indices 0–220.")

    rng = np.random.default_rng(seed)
    affected = np.zeros(X.shape, dtype=bool)

    for feature_index in indices:
        observed_rows = np.flatnonzero(
            np.isfinite(X[:, feature_index])
        )

        if observed_rows.size == 0:
            continue

        selected = rng.random(observed_rows.size) < missing_rate

        # Ensure a non-zero intervention when eligible values exist.
        if not selected.any():
            selected[rng.integers(0, observed_rows.size)] = True

        rows = observed_rows[selected]
        X[rows, feature_index] = np.nan
        affected[rows, feature_index] = True

    return FaultInjectionResult(
        features=X,
        affected_mask=affected,
        scenario="missingness",
        metadata={
            "injected": True,
            "feature_indices": list(indices),
            "requested_missing_rate": missing_rate,
            "seed": seed,
            "affected_cells": int(affected.sum()),
            "affected_rows": int(affected.any(axis=1).sum()),
            "affected_features": np.flatnonzero(
                affected.any(axis=0)
            ).tolist(),
        },
    )


def inject_numeric_shift(
    features: np.ndarray,
    reference_features: np.ndarray,
    feature_indices: tuple[int, ...] = (0, 10, 150),
    shift_std: float = 1.0,
    affected_row_fraction: float = 1.0,
    seed: int = 42,
) -> FaultInjectionResult:
    """
    Add a controlled location shift to selected numerical features.

    Shift magnitude is expressed in reference standard deviations.
    """

    X = _validate_features(features)
    reference = _validate_reference(reference_features)

    if not np.isfinite(shift_std) or shift_std <= 0:
        raise ValueError("shift_std must be positive and finite.")

    if not 0.0 < affected_row_fraction <= 1.0:
        raise ValueError("affected_row_fraction must be in (0, 1].")

    indices = tuple(feature_indices)

    if not indices:
        raise ValueError("At least one feature index is required.")

    if len(set(indices)) != len(indices):
        raise ValueError("Feature indices must be unique.")

    if any(
        not isinstance(i, (int, np.integer))
        or isinstance(i, (bool, np.bool_))
        or i < 0
        or i >= N_NUMERIC_FEATURES
        for i in indices
    ):
        raise ValueError("Numeric shift supports feature indices 0–220.")

    rng = np.random.default_rng(seed)
    affected = np.zeros(X.shape, dtype=bool)
    shifts = {}

    for feature_index in indices:
        reference_values = reference[:, feature_index]
        reference_values = reference_values[
            np.isfinite(reference_values)
        ]

        if reference_values.size < 2:
            raise ValueError(
                f"Insufficient reference values for feature {feature_index}."
            )

        std = float(np.std(reference_values, ddof=1))

        if not np.isfinite(std) or std <= 0:
            raise ValueError(
                f"Feature {feature_index} has zero or invalid reference std."
            )

        eligible_rows = np.flatnonzero(
            np.isfinite(X[:, feature_index])
        )

        if eligible_rows.size == 0:
            raise ValueError(
                f"No observed values available for feature {feature_index}."
            )

        count = max(
            1,
            int(np.ceil(eligible_rows.size * affected_row_fraction)),
        )

        selected_rows = rng.choice(
            eligible_rows,
            size=count,
            replace=False,
        )

        shift = float(shift_std * std)

        X[selected_rows, feature_index] += shift
        affected[selected_rows, feature_index] = True

        shifts[str(feature_index)] = {
            "reference_std": std,
            "applied_shift": shift,
            "affected_rows": int(count),
        }

    return FaultInjectionResult(
        features=X,
        affected_mask=affected,
        scenario="numeric_shift",
        metadata={
            "injected": True,
            "feature_indices": list(indices),
            "shift_std": shift_std,
            "affected_row_fraction": affected_row_fraction,
            "seed": seed,
            "feature_shifts": shifts,
            "affected_cells": int(affected.sum()),
            "affected_rows": int(affected.any(axis=1).sum()),
            "affected_features": np.flatnonzero(
                affected.any(axis=0)
            ).tolist(),
        },
    )


def inject_categorical_shift(
    features: np.ndarray,
    target_category: int = 0,
    target_proportion: float = 0.10,
    seed: int = 42,
) -> FaultInjectionResult:
    """
    Increase the selected category's proportion by changing valid
    values in the categorical feature column.

    target_proportion is the desired final proportion, not the
    fraction of rows to flip.
    """

    X = _validate_features(features)

    if target_category not in (0, 1):
        raise ValueError("target_category must be 0 or 1.")

    if not 0.0 < target_proportion <= 1.0:
        raise ValueError("target_proportion must be in (0, 1].")

    values = X[:, CATEGORICAL_INDEX]

    if not np.isin(values, [0, 1]).all():
        raise ValueError("Categorical feature must contain only 0 and 1.")

    current_count = int(np.sum(values == target_category))
    desired_count = int(np.ceil(target_proportion * len(X)))

    if desired_count <= current_count:
        raise ValueError(
            "Target proportion must be greater than the current "
            "proportion of the selected category."
        )

    eligible_rows = np.flatnonzero(values != target_category)
    required_changes = desired_count - current_count

    if required_changes > eligible_rows.size:
        raise ValueError("Not enough rows available for categorical shift.")

    rng = np.random.default_rng(seed)

    selected_rows = rng.choice(
        eligible_rows,
        size=required_changes,
        replace=False,
    )

    X[selected_rows, CATEGORICAL_INDEX] = target_category

    affected = np.zeros(X.shape, dtype=bool)
    affected[selected_rows, CATEGORICAL_INDEX] = True

    final_count = int(
        np.sum(X[:, CATEGORICAL_INDEX] == target_category)
    )

    return FaultInjectionResult(
        features=X,
        affected_mask=affected,
        scenario="categorical_shift",
        metadata={
            "injected": True,
            "categorical_index": CATEGORICAL_INDEX,
            "target_category": target_category,
            "initial_proportion": current_count / len(X),
            "requested_target_proportion": target_proportion,
            "final_proportion": final_count / len(X),
            "changed_rows": int(required_changes),
            "seed": seed,
            "affected_cells": int(affected.sum()),
            "affected_rows": int(affected.any(axis=1).sum()),
            "affected_features": [CATEGORICAL_INDEX],
        },
    )


def inject_combined_fault(
    features: np.ndarray,
    reference_features: np.ndarray,
    seed: int = 42,
) -> FaultInjectionResult:
    """Apply missingness, numeric and categorical interventions."""

    original = _validate_features(features)

    missing = inject_missingness(
        original,
        feature_indices=(10, 50, 150),
        missing_rate=0.30,
        seed=seed,
    )

    numeric = inject_numeric_shift(
        missing.features,
        reference_features=reference_features,
        feature_indices=(0, 10, 150),
        shift_std=1.0,
        affected_row_fraction=0.50,
        seed=seed + 1,
    )

    categorical = inject_categorical_shift(
        numeric.features,
        target_category=0,
        target_proportion=0.10,
        seed=seed + 2,
    )

    combined_mask = (
        missing.affected_mask
        | numeric.affected_mask
        | categorical.affected_mask
    )

    return FaultInjectionResult(
        features=categorical.features,
        affected_mask=combined_mask,
        scenario="combined_fault",
        metadata={
            "injected": True,
            "seed": seed,
            "components": {
                "missingness": missing.metadata,
                "numeric_shift": numeric.metadata,
                "categorical_shift": categorical.metadata,
            },
            "affected_cells": int(combined_mask.sum()),
            "affected_rows": int(combined_mask.any(axis=1).sum()),
            "affected_features": np.flatnonzero(
                combined_mask.any(axis=0)
            ).tolist(),
        },
    )
