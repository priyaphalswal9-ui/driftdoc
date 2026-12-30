
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

INDICATORS_PATH = REPORTS_DIR / "label_free_daily_indicators.csv"
GROUND_TRUTH_PATH = REPORTS_DIR / "daily_residual_report_group_aware.csv"

OUTPUT_CSV = REPORTS_DIR / "label_free_diagnosis_evaluation.csv"
OUTPUT_MD = REPORTS_DIR / "label_free_diagnosis_summary.md"


def stop_if_outputs_exist():
    existing = [p for p in [OUTPUT_CSV, OUTPUT_MD] if p.exists()]

    if existing:
        names = "\n".join(str(p) for p in existing)
        raise FileExistsError(
            "Output files already exist. Preserving previous results:\n"
            + names
        )


def parse_bool(series):
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "false": False, "1": True, "0": False})
        .fillna(False)
        .astype(bool)
    )


def main():
    print("\nSTAGE B: RETROSPECTIVE VALIDATION")
    print("=" * 60)

    stop_if_outputs_exist()

    if not INDICATORS_PATH.exists():
        raise FileNotFoundError(
            f"Stage A indicators not found: {INDICATORS_PATH}"
        )

    if not GROUND_TRUTH_PATH.exists():
        raise FileNotFoundError(
            f"Ground-truth report not found: {GROUND_TRUTH_PATH}"
        )

    print("Loading existing Stage A indicators...")
    indicators = pd.read_csv(INDICATORS_PATH)

    print("Loading ground-truth daily residual report...")
    ground_truth = pd.read_csv(GROUND_TRUTH_PATH)

    required_indicators = {
        "date", "period", "samples", "label_free_alert",
        "missingness_alert", "low_coverage_alert",
        "feature_114_alert", "prediction_shift_alert"
    }

    required_ground_truth = {
        "date", "period", "samples", "rmse", "mae"
    }

    missing_a = required_indicators - set(indicators.columns)
    missing_b = required_ground_truth - set(ground_truth.columns)

    if missing_a:
        raise ValueError(f"Missing Stage A columns: {sorted(missing_a)}")

    if missing_b:
        raise ValueError(
            f"Missing ground-truth columns: {sorted(missing_b)}"
        )

    # Normalize dates to the same date-only representation.
    indicators["date"] = (
        pd.to_datetime(indicators["date"], utc=True)
        .dt.strftime("%Y-%m-%d")
    )

    ground_truth["date"] = (
        pd.to_datetime(ground_truth["date"], utc=True)
        .dt.strftime("%Y-%m-%d")
    )

    # Align the different period labels.
    period_mapping = {
        "pre": "pre-drift-validation",
        "post": "post-drift"
    }

    ground_truth["period"] = (
        ground_truth["period"].map(period_mapping)
    )

    if ground_truth["period"].isna().any():
        unknown = ground_truth.loc[
            ground_truth["period"].isna(), "period"
        ].unique()
        raise ValueError(f"Unknown ground-truth period labels: {unknown}")

    indicators["label_free_alert"] = parse_bool(
        indicators["label_free_alert"]
    )

    alert_columns = [
        "missingness_alert",
        "low_coverage_alert",
        "feature_114_alert",
        "prediction_shift_alert"
    ]

    for column in alert_columns:
        indicators[column] = parse_bool(indicators[column])

    print("\nMerging on normalized date and aligned period labels...")

    evaluation = indicators.merge(
        ground_truth[
            ["date", "period", "samples", "rmse", "mae"]
        ],
        on=["date", "period"],
        how="left",
        validate="one_to_one",
        suffixes=("_indicator", "_ground_truth")
    )

    if evaluation["rmse"].isna().any():
        missing_dates = evaluation.loc[
            evaluation["rmse"].isna(), "date"
        ].tolist()

        raise ValueError(
            "Ground-truth rows still missing for dates: "
            + ", ".join(missing_dates)
        )

    # Check that both reports describe the same daily sample counts.
    sample_mismatch = (
        evaluation["samples_indicator"]
        != evaluation["samples_ground_truth"]
    )

    if sample_mismatch.any():
        print("\nWARNING: Sample-count mismatches found:")
        print(
            evaluation.loc[
                sample_mismatch,
                [
                    "date",
                    "samples_indicator",
                    "samples_ground_truth"
                ]
            ].to_string(index=False)
        )

    evaluation["alert_correctly_identifies_post"] = (
        evaluation["label_free_alert"]
        & (evaluation["period"] == "post-drift")
    )

    # Retrospective alert evaluation.
    actual_post = evaluation["period"] == "post-drift"
    predicted_alert = evaluation["label_free_alert"]

    tp = int((actual_post & predicted_alert).sum())
    fn = int((actual_post & ~predicted_alert).sum())
    fp = int((~actual_post & predicted_alert).sum())
    tn = int((~actual_post & ~predicted_alert).sum())

    detection_rate = tp / (tp + fn) if (tp + fn) else float("nan")
    false_alarm_rate = fp / (fp + tn) if (fp + tn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")

    print("\nALERT EVALUATION")
    print("-" * 60)
    print(f"True positives:  {tp}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"True negatives:  {tn}")
    print(f"Post-event detection rate: {detection_rate:.3f}")
    print(f"Pre-event false alarm rate: {false_alarm_rate:.3f}")
    print(f"Alert precision: {precision:.3f}")

    print("\nCOMPONENT ALERT COUNTS")
    print("-" * 60)

    component_summary = evaluation.groupby("period")[
        alert_columns + ["label_free_alert"]
    ].sum()

    print(component_summary.to_string())

    # Descriptive comparison of observed performance.
    performance_summary = evaluation.groupby("period").agg(
        days=("date", "count"),
        total_samples=("samples_ground_truth", "sum"),
        mean_daily_rmse=("rmse", "mean"),
        median_daily_rmse=("rmse", "median"),
        mean_daily_mae=("mae", "mean"),
        alert_days=("label_free_alert", "sum")
    )

    print("\nPERIOD PERFORMANCE")
    print("-" * 60)
    print(performance_summary.to_string())

    # Save evaluation dataset.
    evaluation.to_csv(OUTPUT_CSV, index=False)

    # Build a concise research summary.
    summary_lines = [
        "# Label-Free Diagnosis: Retrospective Validation",
        "",
        "## Research question",
        "",
        "Can feature-based monitoring indicators identify the post-event "
        "period without using target labels during Stage A?",
        "",
        "## Experimental separation",
        "",
        "- Stage A indicators were loaded from the previously saved CSV.",
        "- Ground-truth residual and performance reports were used only "
        "in Stage B.",
        "- The period labels were aligned before merging.",
        "- No Stage A predictions or alert thresholds were recalculated.",
        "",
        "## Alert evaluation",
        "",
        f"- True positives: {tp}",
        f"- False positives: {fp}",
        f"- False negatives: {fn}",
        f"- True negatives: {tn}",
        f"- Post-event detection rate: {detection_rate:.4f}",
        f"- Pre-event false alarm rate: {false_alarm_rate:.4f}",
        f"- Alert precision: {precision:.4f}",
        "",
        "## Component alert counts",
        "",
        component_summary.to_markdown(),
        "",
        "## Daily performance by period",
        "",
        performance_summary.to_markdown(),
        "",
        "## Interpretation and limitations",
        "",
        "- This is retrospective validation, not proof of prospective "
        "production performance.",
        "- The pre-event reference contains only a short validation period.",
        "- The alert rule is exploratory and has not been independently "
        "calibrated on a separate dataset.",
        "- Prediction dispersion is not equivalent to model uncertainty.",
        "- Alerts and performance degradation occurring together do not "
        "establish causality.",
        "- High detection accompanied by frequent false alarms would indicate "
        "that the alert rule needs further evaluation.",
        "",
        "## Output",
        "",
        f"- Evaluation CSV: `{OUTPUT_CSV.name}`",
        f"- Summary report: `{OUTPUT_MD.name}`",
    ]

    OUTPUT_MD.write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print("\nSTAGE B COMPLETED")
    print(f"Evaluation CSV: {OUTPUT_CSV}")
    print(f"Summary report: {OUTPUT_MD}")


if __name__ == "__main__":
    main()
