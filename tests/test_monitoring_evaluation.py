import numpy as np
import pandas as pd
import pytest

from src.driftdoc.monitoring.evaluation import (
    evaluate_label_free_diagnosis,
    safe_spearman,
)


def make_data():
    dates = pd.date_range("2023-11-18", periods=8, freq="D", tz="UTC")

    indicators = pd.DataFrame({
        "date": dates,
        "period": [
            "pre-drift-validation"
        ] * 5 + ["post-drift"] * 3,
        "label_free_alert": [
            False, False, False, False, False,
            True, True, False,
        ],
        "avg_numeric_missingness_pct": [
            5, 5, 6, 5, 6, 20, 25, 8
        ],
        "feature_114_coverage_pct": [
            90, 89, 90, 91, 90, 20, 10, 85
        ],
        "low_coverage_feature_count": [
            0, 0, 0, 0, 0, 8, 12, 1
        ],
        "prediction_mean": [
            1, 1.1, 1.0, 1.05, 1.0, 2, 2.5, 1.1
        ],
        "prediction_std": [
            0.5, 0.5, 0.6, 0.5, 0.5, 1, 1.2, 0.5
        ],
        "prediction_ks_stat": [
            0.1, 0.1, 0.1, 0.1, 0.1, 0.8, 0.9, 0.1
        ],
        "mean_feature_ks_stat": [
            0.1, 0.1, 0.1, 0.1, 0.1, 0.5, 0.6, 0.1
        ],
        "fraction_features_ks_ge_0_20": [
            0.1, 0.1, 0.1, 0.1, 0.1, 0.7, 0.8, 0.1
        ],
    })

    truth = pd.DataFrame({
        "date": dates,
        "period": [
            "pre-drift-validation"
        ] * 5 + ["post-drift"] * 3,
        "rmse": [
            1.0, 1.1, 0.9, 1.0, 1.0,
            1.8, 2.0, 1.0,
        ],
        "mae": [
            0.8, 0.9, 0.7, 0.8, 0.8,
            1.4, 1.6, 0.8,
        ],
        "samples": [100] * 8,
    })

    return indicators, truth


def test_evaluation_returns_expected_confusion_matrix():
    indicators, truth = make_data()

    evaluation, summary = evaluate_label_free_diagnosis(
        indicators, truth
    )

    assert len(evaluation) == 8
    assert summary["true_positive"] == 2
    assert summary["false_positive"] == 0
    assert summary["false_negative"] == 0
    assert summary["true_negative"] == 1


def test_evaluation_metrics_are_correct():
    indicators, truth = make_data()

    _, summary = evaluate_label_free_diagnosis(
        indicators, truth
    )

    assert summary["precision"] == pytest.approx(1.0)
    assert summary["recall"] == pytest.approx(1.0)
    assert summary["specificity"] == pytest.approx(1.0)
    assert summary["f1"] == pytest.approx(1.0)


def test_degradation_threshold_uses_pre_event_rmse():
    indicators, truth = make_data()

    _, summary = evaluate_label_free_diagnosis(
        indicators, truth,
        degradation_sd_multiplier=2.0,
    )

    expected = (
        truth.iloc[:5]["rmse"].mean()
        + 2.0 * truth.iloc[:5]["rmse"].std(ddof=1)
    )

    assert summary["degradation_threshold"] == pytest.approx(expected)


def test_detection_delay_is_calculated():
    indicators, truth = make_data()

    _, summary = evaluate_label_free_diagnosis(
        indicators, truth,
        event_date="2023-11-23",
    )

    assert summary["first_post_alert_date"] == "2023-11-23"
    assert summary["first_post_alert_delay_days"] == 0


def test_pre_event_false_alert_count():
    indicators, truth = make_data()

    _, summary = evaluate_label_free_diagnosis(
        indicators, truth
    )

    assert summary["pre_false_alert_days"] == 0


def test_correlation_results_are_returned():
    indicators, truth = make_data()

    _, summary = evaluate_label_free_diagnosis(
        indicators, truth
    )

    assert len(summary["correlations"]) == 8
    assert "spearman_rho" in summary["correlations"][
        "avg_numeric_missingness_pct"
    ]


def test_safe_spearman_detects_positive_relationship():
    x = pd.Series([1, 2, 3, 4, 5])
    y = pd.Series([2, 4, 6, 8, 10])

    rho, p_value = safe_spearman(x, y)

    assert rho == pytest.approx(1.0)
    assert p_value < 0.05


def test_safe_spearman_rejects_insufficient_samples():
    x = pd.Series([1, 2])
    y = pd.Series([2, 4])

    rho, p_value = safe_spearman(x, y)

    assert np.isnan(rho)
    assert np.isnan(p_value)


def test_safe_spearman_handles_constant_values():
    x = pd.Series([1, 1, 1, 1])
    y = pd.Series([2, 3, 4, 5])

    rho, p_value = safe_spearman(x, y)

    assert np.isnan(rho)
    assert np.isnan(p_value)


def test_missing_indicator_column_is_rejected():
    indicators, truth = make_data()
    indicators = indicators.drop(columns=["prediction_mean"])

    with pytest.raises(ValueError, match="Missing indicator columns"):
        evaluate_label_free_diagnosis(indicators, truth)


def test_missing_ground_truth_column_is_rejected():
    indicators, truth = make_data()
    truth = truth.drop(columns=["rmse"])

    with pytest.raises(ValueError, match="Missing ground-truth columns"):
        evaluate_label_free_diagnosis(indicators, truth)


def test_duplicate_indicator_dates_are_rejected():
    indicators, truth = make_data()
    indicators = pd.concat(
        [indicators, indicators.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate"):
        evaluate_label_free_diagnosis(indicators, truth)


def test_insufficient_pre_event_days_are_rejected():
    indicators, truth = make_data()
    indicators = indicators.iloc[4:].copy()
    truth = truth.iloc[4:].copy()

    with pytest.raises(ValueError, match="three pre-drift days"):
        evaluate_label_free_diagnosis(indicators, truth)


def test_negative_threshold_multiplier_is_rejected():
    indicators, truth = make_data()

    with pytest.raises(ValueError, match="cannot be negative"):
        evaluate_label_free_diagnosis(
            indicators, truth,
            degradation_sd_multiplier=-1,
        )


def test_empty_matching_dates_are_rejected():
    indicators, truth = make_data()
    truth["date"] = truth["date"] + pd.Timedelta(days=100)

    with pytest.raises(ValueError, match="No matching dates"):
        evaluate_label_free_diagnosis(indicators, truth)
