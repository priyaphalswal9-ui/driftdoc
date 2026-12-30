
import numpy as np
import pytest

from src.driftdoc.monitoring.indicators import (
    calculate_daily_indicators,
    prepare_reference_statistics,
    safe_ks,
    sample_values,
)


def make_reference(n_samples=500, n_features=223, seed=42):
    rng = np.random.default_rng(seed)

    x = rng.normal(0, 1, size=(n_samples, n_features))

    x[:, 114] = rng.normal(0, 1, size=n_samples)

    # Match the actual dataset's approximate categorical distribution.
    x[:, 221] = rng.choice(
        [0, 1],
        size=n_samples,
        p=[0.0114, 0.9886],
    )

    predictions = (
        2.0
        + 0.5 * x[:, 0]
        + rng.normal(0, 0.1, size=n_samples)
    )

    return x, predictions


def make_reference_stats(x, predictions, config=None):
    return prepare_reference_statistics(
        x,
        predictions,
        config=config,
    )


def test_sample_values_removes_non_finite_values():
    values = np.array([1.0, 2.0, np.nan, np.inf, 3.0])

    result = sample_values(
        values,
        max_size=10,
        rng=np.random.default_rng(42),
    )

    assert len(result) == 3
    assert np.all(np.isfinite(result))


def test_sample_values_respects_maximum_size():
    values = np.arange(100)

    result = sample_values(
        values,
        max_size=20,
        rng=np.random.default_rng(42),
    )

    assert len(result) == 20
    assert len(np.unique(result)) == 20


def test_safe_ks_detects_distribution_difference():
    reference = np.random.default_rng(42).normal(0, 1, 500)
    current = np.random.default_rng(43).normal(3, 1, 500)

    statistic, p_value = safe_ks(reference, current)

    assert statistic > 0
    assert p_value < 0.01


def test_safe_ks_returns_nan_for_small_samples():
    statistic, p_value = safe_ks(
        np.arange(10),
        np.arange(10),
    )

    assert np.isnan(statistic)
    assert np.isnan(p_value)


def test_reference_statistics_are_created():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    assert reference.feature_coverage.shape == (223,)
    assert len(reference.feature_samples) == 223
    assert reference.prediction_sample.ndim == 1
    assert 0 <= reference.feature_114_coverage <= 1


def test_reference_statistics_store_categorical_distribution():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    assert reference.categorical_reference_counts is not None
    assert reference.categorical_reference_counts.sum() == len(x)

    assert (
        0.0
        <= reference.categorical_reference_proportion
        <= 1.0
    )


def test_reference_statistics_reject_invalid_dimensions():
    x = np.ones(100)
    predictions = np.ones(100)

    with pytest.raises(ValueError):
        prepare_reference_statistics(x, predictions)


def test_reference_statistics_reject_mismatched_predictions():
    x, predictions = make_reference()

    with pytest.raises(ValueError):
        prepare_reference_statistics(x, predictions[:-1])


def test_reference_statistics_reject_invalid_feature_114_index():
    x, predictions = make_reference()

    from src.driftdoc.monitoring.indicators import IndicatorConfig

    config = IndicatorConfig(feature_114_index=300)

    with pytest.raises(ValueError):
        prepare_reference_statistics(
            x,
            predictions,
            config=config,
        )


def test_daily_indicators_return_expected_fields():
    x, predictions = make_reference()
    reference = make_reference_stats(x, predictions)

    result = calculate_daily_indicators(
        x,
        predictions,
        reference,
    )

    expected_fields = {
        "samples",
        "avg_numeric_missingness_pct",
        "feature_114_coverage_pct",
        "low_coverage_feature_count",
        "prediction_mean",
        "prediction_std",
        "prediction_p10",
        "prediction_median",
        "prediction_p90",
        "prediction_ks_stat",
        "prediction_ks_p",
        "mean_feature_ks_stat",
        "fraction_features_ks_ge_0_20",
        "missingness_alert",
        "low_coverage_alert",
        "feature_114_alert",
        "prediction_shift_alert",
        "categorical_reference_proportion",
        "categorical_current_proportion",
        "categorical_effect_size",
        "categorical_chi2_stat",
        "categorical_alert",
        "label_free_alert",
    }

    assert set(result) == expected_fields


def test_clean_categorical_distribution_does_not_alert():
    x, predictions = make_reference(
        n_samples=5000,
        seed=42,
    )

    reference = make_reference_stats(x, predictions)

    result = calculate_daily_indicators(
        x.copy(),
        predictions,
        reference,
    )

    assert result["categorical_effect_size"] < 0.05
    assert result["categorical_alert"] is False


def test_injected_categorical_shift_is_detected():
    x, predictions = make_reference(
        n_samples=5000,
        seed=42,
    )

    reference = make_reference_stats(x, predictions)

    shifted = x.copy()

    rng = np.random.default_rng(100)

    current_category_zero = np.sum(shifted[:, 221] == 0)
    target_count = int(0.10 * len(shifted))

    if target_count > current_category_zero:
        candidates = np.flatnonzero(shifted[:, 221] == 1)

        selected = rng.choice(
            candidates,
            size=target_count - current_category_zero,
            replace=False,
        )

        shifted[selected, 221] = 0

    result = calculate_daily_indicators(
        shifted,
        predictions,
        reference,
    )

    assert result["categorical_current_proportion"] >= 0.09
    assert result["categorical_effect_size"] >= 0.05
    assert result["categorical_alert"] is True


def test_categorical_monitoring_handles_missing_values():
    x, predictions = make_reference(n_samples=1000)

    reference = make_reference_stats(x, predictions)

    current = x.copy()
    current[:100, 221] = np.nan

    result = calculate_daily_indicators(
        current,
        predictions,
        reference,
    )

    assert np.isfinite(result["categorical_current_proportion"])
    assert isinstance(result["categorical_alert"], bool)


def test_categorical_monitoring_rejects_invalid_categories():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    current = x.copy()
    current[0, 221] = 2

    with pytest.raises(ValueError):
        calculate_daily_indicators(
            current,
            predictions,
            reference,
        )


def test_daily_indicators_detect_prediction_shift():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    shifted_predictions = predictions + 5

    result = calculate_daily_indicators(
        x,
        shifted_predictions,
        reference,
    )

    assert result["prediction_shift_alert"] is True
    assert result["label_free_alert"] is True


def test_daily_indicators_detect_low_coverage():
    x, predictions = make_reference(n_samples=500)

    reference = make_reference_stats(x, predictions)

    current = x.copy()

    for index in [0, 1, 2, 3, 4, 5]:
        current[:, index] = np.nan

    result = calculate_daily_indicators(
        current,
        predictions,
        reference,
    )

    assert result["low_coverage_alert"] is True
    assert result["low_coverage_feature_count"] >= 5


def test_daily_indicators_reject_empty_daily_data():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    with pytest.raises(ValueError):
        calculate_daily_indicators(
            np.empty((0, 223)),
            np.array([]),
            reference,
        )


def test_daily_indicators_reject_mismatched_predictions():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    with pytest.raises(ValueError):
        calculate_daily_indicators(
            x,
            predictions[:-1],
            reference,
        )


def test_daily_indicators_reject_feature_count_mismatch():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    with pytest.raises(ValueError):
        calculate_daily_indicators(
            x[:, :-1],
            predictions,
            reference,
        )


def test_daily_indicators_are_deterministic():
    x, predictions = make_reference()

    reference = make_reference_stats(x, predictions)

    first = calculate_daily_indicators(
        x,
        predictions,
        reference,
    )

    second = calculate_daily_indicators(
        x,
        predictions,
        reference,
    )

    assert first == second
