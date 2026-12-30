
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


@dataclass(frozen=True)
class IndicatorConfig:
    feature_114_index: int = 114
    reference_sample_size: int = 10_000
    daily_sample_size: int = 5_000
    random_seed: int = 42
    missingness_z_threshold: float = 3.0
    low_coverage_ratio: float = 0.50
    low_coverage_feature_count: int = 5
    prediction_ks_p_threshold: float = 0.01
    ks_method: str = "asymp"

    # Binary categorical feature monitoring.
    categorical_feature_index: int = 221
    categorical_reference_category: int = 0
    categorical_alpha: float = 0.01
    categorical_min_effect_size: float = 0.05


@dataclass
class ReferenceStatistics:
    missingness_mean: float
    missingness_std: float
    feature_coverage: np.ndarray
    feature_114_coverage: float
    prediction_sample: np.ndarray
    feature_samples: list[np.ndarray]
    categorical_reference_proportion: float = np.nan
    categorical_reference_counts: np.ndarray | None = None


def sample_values(
    values: np.ndarray,
    max_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Remove non-finite values and optionally sample without replacement."""

    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) > max_size:
        selected = rng.choice(
            len(values),
            size=max_size,
            replace=False,
        )
        values = values[selected]

    return values


def safe_ks(
    reference: np.ndarray,
    current: np.ndarray,
    method: str = "asymp",
) -> tuple[float, float]:
    """Return a two-sample KS statistic and p-value safely."""

    reference = np.asarray(reference)
    current = np.asarray(current)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) < 20 or len(current) < 20:
        return np.nan, np.nan

    result = ks_2samp(
        reference,
        current,
        method=method,
    )

    return float(result.statistic), float(result.pvalue)


def _binary_category_counts(
    values: np.ndarray,
    category: int,
) -> np.ndarray:
    """Count the selected category and the other binary category."""

    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.array([0, 0], dtype=int)

    unique_values = np.unique(values)

    if not np.all(np.isin(unique_values, [0, 1])):
        raise ValueError(
            "Categorical monitoring currently expects binary values 0 and 1."
        )

    selected_count = int(np.sum(values == category))
    other_count = len(values) - selected_count

    return np.array([selected_count, other_count], dtype=int)


def _categorical_drift_test(
    reference_counts: np.ndarray | None,
    current_counts: np.ndarray,
    reference_proportion: float,
    config: IndicatorConfig,
) -> tuple[float, float, float, bool]:
    """Compare binary category proportions using a 2x2 chi-square test."""

    if reference_counts is None:
        return np.nan, np.nan, np.nan, False

    if np.sum(reference_counts) == 0 or np.sum(current_counts) == 0:
        return np.nan, np.nan, np.nan, False

    current_proportion = (
        current_counts[0] / np.sum(current_counts)
    )

    effect_size = abs(
        current_proportion - reference_proportion
    )

    contingency = np.vstack([
        reference_counts,
        current_counts,
    ])

    try:
        result = chi2_contingency(
            contingency,
            correction=False,
        )
        p_value = float(result.pvalue)
        statistic = float(result.statistic)
    except ValueError:
        return current_proportion, np.nan, effect_size, False

    alert = (
        p_value < config.categorical_alpha
        and effect_size >= config.categorical_min_effect_size
    )

    return current_proportion, statistic, effect_size, bool(alert)


def prepare_reference_statistics(
    reference_features: np.ndarray,
    reference_predictions: np.ndarray,
    config: IndicatorConfig | None = None,
    rng: np.random.Generator | None = None,
) -> ReferenceStatistics:
    """Prepare reference statistics and samples once."""

    config = config or IndicatorConfig()

    if rng is None:
        rng = np.random.default_rng(config.random_seed)

    reference_features = np.asarray(reference_features)
    reference_predictions = np.asarray(reference_predictions)

    if reference_features.ndim != 2:
        raise ValueError("Reference features must be two-dimensional.")

    if reference_features.shape[0] < 2:
        raise ValueError("At least two reference rows are required.")

    if not 0 <= config.feature_114_index < reference_features.shape[1]:
        raise ValueError("Feature 114 index is outside the feature matrix.")

    if config.reference_sample_size < 1:
        raise ValueError("Reference sample size must be positive.")

    if reference_predictions.ndim != 1:
        raise ValueError("Reference predictions must be one-dimensional.")

    if len(reference_predictions) != len(reference_features):
        raise ValueError(
            "Reference predictions and features must have equal row counts."
        )

    reference_missingness = np.isnan(reference_features).mean(axis=1)

    reference_feature_coverage = np.mean(
        ~np.isnan(reference_features),
        axis=0,
    )

    prediction_sample = sample_values(
        reference_predictions,
        config.reference_sample_size,
        rng,
    )

    feature_samples = []

    for feature_index in range(reference_features.shape[1]):
        values = sample_values(
            reference_features[:, feature_index],
            config.reference_sample_size,
            rng,
        )
        feature_samples.append(values)

    categorical_reference_counts = None
    categorical_reference_proportion = np.nan

    categorical_index = config.categorical_feature_index

    # Skip categorical monitoring for smaller synthetic feature matrices.
    if 0 <= categorical_index < reference_features.shape[1]:
        categorical_reference_counts = _binary_category_counts(
            reference_features[:, categorical_index],
            config.categorical_reference_category,
        )

        total = int(categorical_reference_counts.sum())

        if total > 0:
            categorical_reference_proportion = float(
                categorical_reference_counts[0] / total
            )

    return ReferenceStatistics(
        missingness_mean=float(reference_missingness.mean()),
        missingness_std=float(reference_missingness.std(ddof=1)),
        feature_coverage=reference_feature_coverage,
        feature_114_coverage=float(
            reference_feature_coverage[config.feature_114_index]
        ),
        prediction_sample=prediction_sample,
        feature_samples=feature_samples,
        categorical_reference_proportion=categorical_reference_proportion,
        categorical_reference_counts=categorical_reference_counts,
    )


def calculate_daily_indicators(
    day_features: np.ndarray,
    day_predictions: np.ndarray,
    reference: ReferenceStatistics,
    config: IndicatorConfig | None = None,
    rng: np.random.Generator | None = None,
) -> dict:
    """Calculate one day's label-free indicators and alert components."""

    config = config or IndicatorConfig()

    if rng is None:
        rng = np.random.default_rng(config.random_seed)

    day_features = np.asarray(day_features)
    day_predictions = np.asarray(day_predictions)

    if day_features.ndim != 2 or len(day_features) == 0:
        raise ValueError("Daily features must be a non-empty 2D matrix.")

    if day_predictions.ndim != 1:
        raise ValueError("Daily predictions must be one-dimensional.")

    if len(day_predictions) != len(day_features):
        raise ValueError(
            "Daily predictions and features must have equal row counts."
        )

    if day_features.shape[1] != len(reference.feature_coverage):
        raise ValueError("Daily and reference feature counts do not match.")

    if len(reference.feature_samples) != day_features.shape[1]:
        raise ValueError("Reference feature samples do not match feature count.")

    if config.daily_sample_size < 1:
        raise ValueError("Daily sample size must be positive.")

    day_missingness = np.isnan(day_features).mean(axis=1)

    daily_feature_coverage = np.mean(
        ~np.isnan(day_features),
        axis=0,
    )

    eligible_features = reference.feature_coverage >= 0.20

    low_coverage_features = (
        eligible_features
        & (
            daily_feature_coverage
            < config.low_coverage_ratio * reference.feature_coverage
        )
    )

    low_coverage_feature_count = int(low_coverage_features.sum())

    feature_114_coverage = float(
        daily_feature_coverage[config.feature_114_index]
    )

    prediction_ks_stat, prediction_ks_p = safe_ks(
        reference.prediction_sample,
        day_predictions,
        method=config.ks_method,
    )

    feature_ks_statistics = []

    for feature_index in range(day_features.shape[1]):
        reference_values = reference.feature_samples[feature_index]

        current_values = sample_values(
            day_features[:, feature_index],
            config.daily_sample_size,
            rng,
        )

        if len(reference_values) < 20 or len(current_values) < 20:
            continue

        result = ks_2samp(
            reference_values,
            current_values,
            method=config.ks_method,
        )

        feature_ks_statistics.append(float(result.statistic))

    if feature_ks_statistics:
        feature_ks_array = np.asarray(feature_ks_statistics)

        mean_feature_ks = float(feature_ks_array.mean())

        fraction_feature_ks_large = float(
            np.mean(feature_ks_array >= 0.20)
        )
    else:
        mean_feature_ks = np.nan
        fraction_feature_ks_large = np.nan

    missingness_alert = (
        float(day_missingness.mean())
        > (
            reference.missingness_mean
            + config.missingness_z_threshold
            * reference.missingness_std
        )
    )

    low_coverage_alert = (
        low_coverage_feature_count
        >= config.low_coverage_feature_count
    )

    feature_114_alert = (
        feature_114_coverage
        < (
            config.low_coverage_ratio
            * reference.feature_114_coverage
        )
    )

    prediction_shift_alert = (
        pd.notna(prediction_ks_p)
        and prediction_ks_p < config.prediction_ks_p_threshold
    )

    categorical_index = config.categorical_feature_index

    categorical_counts = None
    categorical_proportion = np.nan
    categorical_ks_stat = np.nan
    categorical_effect_size = np.nan
    categorical_alert = False

    if 0 <= categorical_index < day_features.shape[1]:
        categorical_counts = _binary_category_counts(
            day_features[:, categorical_index],
            config.categorical_reference_category,
        )

        (
            categorical_proportion,
            categorical_ks_stat,
            categorical_effect_size,
            categorical_alert,
        ) = _categorical_drift_test(
            reference.categorical_reference_counts,
            categorical_counts,
            reference.categorical_reference_proportion,
            config,
        )

    label_free_alert = any([
        missingness_alert,
        low_coverage_alert,
        feature_114_alert,
        prediction_shift_alert,
        categorical_alert,
    ])

    return {
        "samples": len(day_features),
        "avg_numeric_missingness_pct": float(
            day_missingness.mean() * 100
        ),
        "feature_114_coverage_pct": feature_114_coverage * 100,
        "low_coverage_feature_count": low_coverage_feature_count,
        "prediction_mean": float(np.mean(day_predictions)),
        "prediction_std": float(np.std(day_predictions, ddof=1)),
        "prediction_p10": float(np.quantile(day_predictions, 0.10)),
        "prediction_median": float(np.median(day_predictions)),
        "prediction_p90": float(np.quantile(day_predictions, 0.90)),
        "prediction_ks_stat": prediction_ks_stat,
        "prediction_ks_p": prediction_ks_p,
        "mean_feature_ks_stat": mean_feature_ks,
        "fraction_features_ks_ge_0_20": fraction_feature_ks_large,
        "missingness_alert": bool(missingness_alert),
        "low_coverage_alert": bool(low_coverage_alert),
        "feature_114_alert": bool(feature_114_alert),
        "prediction_shift_alert": bool(prediction_shift_alert),
        "categorical_reference_proportion": (
            reference.categorical_reference_proportion
        ),
        "categorical_current_proportion": categorical_proportion,
        "categorical_effect_size": categorical_effect_size,
        "categorical_chi2_stat": categorical_ks_stat,
        "categorical_alert": bool(categorical_alert),
        "label_free_alert": bool(label_free_alert),
    }
