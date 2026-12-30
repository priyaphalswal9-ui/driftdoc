from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


CORRELATION_COLUMNS = [
    "avg_numeric_missingness_pct",
    "feature_114_coverage_pct",
    "low_coverage_feature_count",
    "prediction_mean",
    "prediction_std",
    "prediction_ks_stat",
    "mean_feature_ks_stat",
    "fraction_features_ks_ge_0_20",
]


def safe_spearman(
    x: pd.Series,
    y: pd.Series,
) -> tuple[float, float]:
    """Calculate Spearman correlation using valid paired observations."""

    x_numeric = pd.to_numeric(x, errors="coerce").to_numpy(dtype=float)
    y_numeric = pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)

    valid = np.isfinite(x_numeric) & np.isfinite(y_numeric)
    x_valid = x_numeric[valid]
    y_valid = y_numeric[valid]

    if len(x_valid) < 3:
        return float("nan"), float("nan")

    if np.unique(x_valid).size < 2 or np.unique(y_valid).size < 2:
        return float("nan"), float("nan")

    result = spearmanr(x_valid, y_valid)

    return float(result.statistic), float(result.pvalue)


def evaluate_label_free_diagnosis(
    daily_indicators: pd.DataFrame,
    ground_truth: pd.DataFrame,
    event_date: str | date = "2023-11-23",
    degradation_sd_multiplier: float = 2.0,
) -> tuple[pd.DataFrame, dict]:
    """
    Retrospectively evaluate label-free alerts against daily RMSE.

    Ground-truth labels are used only in this evaluation stage.
    """

    if degradation_sd_multiplier < 0:
        raise ValueError("degradation_sd_multiplier cannot be negative.")

    required_indicators = {
        "date",
        "period",
        "label_free_alert",
        *CORRELATION_COLUMNS,
    }

    required_ground_truth = {
        "date",
        "period",
        "rmse",
        "mae",
        "samples",
    }

    missing_indicators = required_indicators - set(daily_indicators.columns)
    missing_ground_truth = required_ground_truth - set(ground_truth.columns)

    if missing_indicators:
        raise ValueError(
            f"Missing indicator columns: {sorted(missing_indicators)}"
        )

    if missing_ground_truth:
        raise ValueError(
            f"Missing ground-truth columns: {sorted(missing_ground_truth)}"
        )

    indicators = daily_indicators.copy()
    truth = ground_truth.copy()

    indicators["date"] = pd.to_datetime(
        indicators["date"], utc=True, errors="raise"
    ).dt.normalize()

    truth["date"] = pd.to_datetime(
        truth["date"], utc=True, errors="raise"
    ).dt.normalize()

    if indicators.duplicated(["date", "period"]).any():
        raise ValueError("Daily indicators contain duplicate date-period rows.")

    if truth.duplicated(["date", "period"]).any():
        raise ValueError("Ground truth contains duplicate date-period rows.")

    truth["rmse"] = pd.to_numeric(truth["rmse"], errors="coerce")
    truth["mae"] = pd.to_numeric(truth["mae"], errors="coerce")
    truth["samples"] = pd.to_numeric(truth["samples"], errors="coerce")

    if not np.isfinite(truth["rmse"]).all():
        raise ValueError("Ground-truth RMSE must contain finite values.")

    if not np.isfinite(truth["mae"]).all():
        raise ValueError("Ground-truth MAE must contain finite values.")

    if (truth["samples"] <= 0).any():
        raise ValueError("Ground-truth sample counts must be positive.")

    evaluation = indicators.merge(
        truth[["date", "period", "rmse", "mae", "samples"]],
        on=["date", "period"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_ground_truth"),
    )

    if evaluation.empty:
        raise ValueError("No matching dates between indicators and ground truth.")

    evaluation = evaluation.sort_values("date").reset_index(drop=True)

    pre = evaluation[evaluation["period"] == "pre-drift-validation"].copy()
    post = evaluation[evaluation["period"] == "post-drift"].copy()

    if len(pre) < 3:
        raise ValueError("At least three pre-drift days are required.")

    if len(post) < 1:
        raise ValueError("At least one post-drift day is required.")

    pre_rmse_mean = float(pre["rmse"].mean())
    pre_rmse_std = float(pre["rmse"].std(ddof=1))

    if not np.isfinite(pre_rmse_std):
        raise ValueError("Could not calculate pre-drift RMSE standard deviation.")

    degradation_threshold = (
        pre_rmse_mean + degradation_sd_multiplier * pre_rmse_std
    )

    evaluation["degraded_day"] = (
        evaluation["rmse"] > degradation_threshold
    )

    evaluation["rmse_increase_vs_pre_mean_pct"] = (
        (evaluation["rmse"] / pre_rmse_mean) - 1.0
    ) * 100.0

    post["degraded_day"] = post["rmse"] > degradation_threshold

    post_alert = post["label_free_alert"].astype(bool)
    post_degraded = post["degraded_day"].astype(bool)

    tp = int((post_alert & post_degraded).sum())
    fp = int((post_alert & ~post_degraded).sum())
    fn = int((~post_alert & post_degraded).sum())
    tn = int((~post_alert & ~post_degraded).sum())

    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    specificity = tn / (tn + fp) if tn + fp else float("nan")

    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision)
        and np.isfinite(recall)
        and precision + recall > 0
        else float("nan")
    )

    pre_false_alert_days = int(
        pre["label_free_alert"].astype(bool).sum()
    )

    post_alert_dates = post.loc[
        post["label_free_alert"].astype(bool), "date"
    ]

    first_post_alert = (
        post_alert_dates.min() if not post_alert_dates.empty else pd.NaT
    )

    event_timestamp = pd.Timestamp(event_date)

    if event_timestamp.tzinfo is None:
        event_timestamp = event_timestamp.tz_localize("UTC")
    else:
        event_timestamp = event_timestamp.tz_convert("UTC")

    first_alert_delay_days = (
        int((first_post_alert - event_timestamp.normalize()).days)
        if pd.notna(first_post_alert)
        else None
    )

    correlations = {}

    for column in CORRELATION_COLUMNS:
        coefficient, p_value = safe_spearman(
            post[column],
            post["rmse"],
        )

        correlations[column] = {
            "spearman_rho": coefficient,
            "p_value": p_value,
        }

    summary = {
        "pre_days": int(len(pre)),
        "post_days": int(len(post)),
        "pre_rmse_mean": pre_rmse_mean,
        "pre_rmse_std": pre_rmse_std,
        "degradation_threshold": float(degradation_threshold),
        "degradation_sd_multiplier": float(degradation_sd_multiplier),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "post_event_detection_rate": (
            float(post_alert.sum() / len(post))
        ),
        "pre_false_alert_days": pre_false_alert_days,
        "first_post_alert_date": (
            first_post_alert.strftime("%Y-%m-%d")
            if pd.notna(first_post_alert)
            else None
        ),
        "first_post_alert_delay_days": first_alert_delay_days,
        "correlations": correlations,
    }

    return evaluation, summary

