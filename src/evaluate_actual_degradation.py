
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

INPUT_FILE = REPORTS_DIR / "label_free_diagnosis_evaluation.csv"

OUTPUT_CSV = REPORTS_DIR / "label_free_degradation_classification_v1.csv"
OUTPUT_MD = REPORTS_DIR / "label_free_degradation_analysis_v1.md"

DEGRADATION_SD_MULTIPLIER = 2.0

ALERT_COLUMNS = [
    "missingness_alert",
    "low_coverage_alert",
    "feature_114_alert",
    "prediction_shift_alert",
    "label_free_alert",
]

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


def markdown_table(frame):
    """Generate Markdown without requiring tabulate."""

    display = frame.copy()

    headers = [str(column) for column in display.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in display.itertuples(index=False, name=None):
        values = []

        for value in row:
            if pd.isna(value):
                values.append("NA")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{value:.5f}")
            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    return "\n".join(lines)


def safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    precision = safe_ratio(tp, tp + fp)
    recall = safe_ratio(tp, tp + fn)
    specificity = safe_ratio(tn, tn + fp)

    f1 = (
        2 * precision * recall / (precision + recall)
        if (
            pd.notna(precision)
            and pd.notna(recall)
            and precision + recall > 0
        )
        else np.nan
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def main():

    print("=" * 65)
    print("ACTUAL DEGRADATION CLASSIFICATION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    existing = [
        path for path in [OUTPUT_CSV, OUTPUT_MD]
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "Existing output detected. Preserve it before rerunning:\n"
            + "\n".join(str(path) for path in existing)
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "date",
        "period",
        "rmse",
        "mae",
        "label_free_alert",
        *ALERT_COLUMNS[:-1],
        *CORRELATION_COLUMNS,
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["date"] = pd.to_datetime(df["date"], utc=True)

    for column in ALERT_COLUMNS:
        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False})
        )

        if df[column].isna().any():
            raise ValueError(f"Invalid values in {column}")

    df = df.sort_values("date").reset_index(drop=True)

    pre = df[df["period"] == "pre-drift-validation"].copy()
    post = df[df["period"] == "post-drift"].copy()

    if len(pre) < 3 or len(post) == 0:
        raise ValueError("Insufficient pre-event or post-event days.")

    # --------------------------------------------------------
    # 1. Estimate degradation threshold from pre-event days
    # --------------------------------------------------------

    reference_mean = float(pre["rmse"].mean())
    reference_std = float(pre["rmse"].std(ddof=1))

    threshold = (
        reference_mean
        + DEGRADATION_SD_MULTIPLIER * reference_std
    )

    print(f"\nPre-event days: {len(pre)}")
    print(f"Post-event days: {len(post)}")
    print(f"Reference RMSE mean: {reference_mean:.6f}")
    print(f"Reference RMSE std: {reference_std:.6f}")
    print(f"Degradation threshold: {threshold:.6f}")

    # --------------------------------------------------------
    # 2. Ground-truth daily degradation classification
    # --------------------------------------------------------

    df["degraded_day"] = df["rmse"] > threshold

    df["rmse_excess_over_threshold"] = (
        df["rmse"] - threshold
    )

    # --------------------------------------------------------
    # 3. Full-period classification
    # --------------------------------------------------------

    overall = calculate_metrics(
        df["degraded_day"],
        df["label_free_alert"],
    )

    # --------------------------------------------------------
    # 4. Post-event classification
    # --------------------------------------------------------

    post = df[df["period"] == "post-drift"].copy()

    post_metrics = calculate_metrics(
        post["degraded_day"],
        post["label_free_alert"],
    )

    post_degraded_days = int(post["degraded_day"].sum())
    post_alert_days = int(post["label_free_alert"].sum())

    # --------------------------------------------------------
    # 5. First alert and first actual degradation
    # --------------------------------------------------------

    first_alert = post.loc[
        post["label_free_alert"], "date"
    ]

    first_degraded = post.loc[
        post["degraded_day"], "date"
    ]

    first_alert_date = (
        first_alert.min() if len(first_alert) else pd.NaT
    )

    first_degraded_date = (
        first_degraded.min() if len(first_degraded) else pd.NaT
    )

    if pd.notna(first_alert_date) and pd.notna(first_degraded_date):
        alert_vs_degradation_days = int(
            (first_degraded_date - first_alert_date).days
        )
    else:
        alert_vs_degradation_days = np.nan

    # --------------------------------------------------------
    # 6. Component-wise counts
    # --------------------------------------------------------

    component_counts = (
        df.groupby("period")[ALERT_COLUMNS]
        .sum()
        .astype(int)
    )

    # --------------------------------------------------------
    # 7. Correlations with actual RMSE
    # --------------------------------------------------------

    correlation_records = []

    for column in CORRELATION_COLUMNS:

        valid = post[[column, "rmse"]].dropna()

        if (
            len(valid) < 3
            or valid[column].nunique() < 2
            or valid["rmse"].nunique() < 2
        ):
            rho = np.nan
            p_value = np.nan
        else:
            result = spearmanr(valid[column], valid["rmse"])
            rho = float(result.statistic)
            p_value = float(result.pvalue)

        correlation_records.append({
            "indicator": column,
            "spearman_rho": rho,
            "p_value": p_value,
            "days": len(valid),
        })

    correlations = pd.DataFrame(correlation_records)

    # --------------------------------------------------------
    # 8. Daily classification output
    # --------------------------------------------------------

    df["classification_result"] = np.select(
        [
            df["degraded_day"] & df["label_free_alert"],
            ~df["degraded_day"] & df["label_free_alert"],
            df["degraded_day"] & ~df["label_free_alert"],
        ],
        [
            "true_positive",
            "false_positive",
            "false_negative",
        ],
        default="true_negative",
    )

    # --------------------------------------------------------
    # 9. Period performance
    # --------------------------------------------------------

    period_summary = (
        df.groupby("period")
        .agg(
            days=("date", "count"),
            degraded_days=("degraded_day", "sum"),
            alert_days=("label_free_alert", "sum"),
            mean_rmse=("rmse", "mean"),
            median_rmse=("rmse", "median"),
            mean_mae=("mae", "mean"),
        )
        .round(6)
    )

    # --------------------------------------------------------
    # 10. Save independent outputs
    # --------------------------------------------------------

    df.to_csv(OUTPUT_CSV, index=False)

    lines = [
        "# DriftDoc: Actual Degradation Classification",
        "",
        "## 1. Research question",
        "",
        (
            "Do label-free monitoring alerts correspond to days "
            "when observed model RMSE exceeds a threshold derived "
            "from the pre-event reference period?"
        ),
        "",
        "## 2. Method",
        "",
        (
            f"Degradation threshold = pre-event mean daily RMSE + "
            f"{DEGRADATION_SD_MULTIPLIER:.1f} × pre-event daily RMSE standard deviation."
        ),
        "",
        f"- Pre-event reference days: {len(pre)}",
        f"- Post-event evaluation days: {len(post)}",
        f"- Reference RMSE mean: {reference_mean:.6f}",
        f"- Reference RMSE standard deviation: {reference_std:.6f}",
        f"- Degradation threshold: {threshold:.6f}",
        "",
        (
            "A day is classified as degraded when its observed daily "
            "RMSE is strictly greater than this threshold."
        ),
        "",
        "## 3. Full-period classification",
        "",
        markdown_table(pd.DataFrame([overall])),
        "",
        "## 4. Post-event classification",
        "",
        markdown_table(pd.DataFrame([post_metrics])),
        "",
        f"- Post-event days above threshold: {post_degraded_days}/{len(post)}",
        f"- Post-event alert days: {post_alert_days}/{len(post)}",
        "",
        "## 5. Period-level performance",
        "",
        markdown_table(period_summary.reset_index()),
        "",
        "## 6. Component-wise alert counts",
        "",
        markdown_table(component_counts.reset_index()),
        "",
        "## 7. Timing",
        "",
        (
            f"- First post-event alert: {first_alert_date.date()}"
            if pd.notna(first_alert_date)
            else "- First post-event alert: None"
        ),
        (
            f"- First post-event degraded day: {first_degraded_date.date()}"
            if pd.notna(first_degraded_date)
            else "- First post-event degraded day: None"
        ),
        (
            f"- First degradation date minus first alert date: "
            f"{alert_vs_degradation_days} calendar days"
            if pd.notna(alert_vs_degradation_days)
            else "- Alert/degradation timing comparison: unavailable"
        ),
        "",
        "## 8. Post-event indicator correlations with RMSE",
        "",
        markdown_table(correlations),
        "",
        (
            "Spearman correlations are descriptive associations. "
            "They do not establish causality. The p-values are "
            "exploratory and are not adjusted for multiple comparisons."
        ),
        "",
        "## 9. Limitations",
        "",
        "- The reference period contains only seven pre-event days.",
        "- Mean plus two standard deviations is an exploratory threshold.",
        "- Daily RMSE is an observed retrospective metric, not available during Stage A.",
        "- This analysis evaluates correspondence, not causal attribution.",
        "- The alert rule and degradation threshold have not been independently calibrated.",
        "- Correlations across daily observations may be affected by temporal dependence.",
        "- External dataset validation is still required.",
        "",
        "## 10. Interpretation",
        "",
        (
            "This analysis separates event detection from actual "
            "performance-degradation classification. The resulting "
            "confusion matrices should be interpreted against the "
            "explicit RMSE threshold defined above, not merely against "
            "the pre-event/post-event date boundary."
        ),
        "",
        "## 11. Output",
        "",
        f"- `{OUTPUT_CSV.name}`",
        f"- `{OUTPUT_MD.name}`",
        "",
        "Both files were generated from the existing evaluation CSV. "
        "Stage A and Stage B were not rerun.",
    ]

    OUTPUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --------------------------------------------------------
    # 11. Console results
    # --------------------------------------------------------

    print("\nFULL-PERIOD CLASSIFICATION")
    print(pd.DataFrame([overall]).to_string(index=False))

    print("\nPOST-EVENT CLASSIFICATION")
    print(pd.DataFrame([post_metrics]).to_string(index=False))

    print(
        f"\nPost-event degraded days: "
        f"{post_degraded_days}/{len(post)}"
    )

    print("\nPERIOD SUMMARY")
    print(period_summary)

    print("\nCORRELATIONS")
    print(correlations.to_string(index=False))

    print("\nNew files saved:")
    print(OUTPUT_CSV)
    print(OUTPUT_MD)

    print("\nOriginal Stage A and Stage B files remain untouched.")


if __name__ == "__main__":
    main()
