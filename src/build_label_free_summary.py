
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

INPUT_FILE = REPORTS_DIR / "label_free_diagnosis_evaluation.csv"
OUTPUT_FILE = REPORTS_DIR / "label_free_diagnosis_summary.md"


def main():
    print("Building label-free diagnosis research summary...")

    # Preserve all existing research outputs.
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required evaluation file not found: {INPUT_FILE}"
        )

    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"Summary already exists: {OUTPUT_FILE}\n"
            "Rename or preserve it before generating another version."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "date",
        "period",
        "samples_ground_truth",
        "rmse",
        "mae",
        "label_free_alert",
        "missingness_alert",
        "low_coverage_alert",
        "feature_114_alert",
        "prediction_shift_alert",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Normalize boolean columns.
    boolean_columns = [
        "label_free_alert",
        "missingness_alert",
        "low_coverage_alert",
        "feature_114_alert",
        "prediction_shift_alert",
    ]

    for col in boolean_columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"true": True, "false": False})
        )

        if df[col].isna().any():
            raise ValueError(f"Invalid boolean values in {col}")

    # Define ground-truth classes.
    actual_post = df["period"].eq("post-drift")
    predicted_post = df["label_free_alert"]

    tp = int((actual_post & predicted_post).sum())
    fn = int((actual_post & ~predicted_post).sum())
    fp = int((~actual_post & predicted_post).sum())
    tn = int((~actual_post & ~predicted_post).sum())

    detection_rate = tp / (tp + fn) if tp + fn else 0
    false_alarm_rate = fp / (fp + tn) if fp + tn else 0
    precision = tp / (tp + fp) if tp + fp else 0

    # Component-wise alert counts.
    components = [
        "missingness_alert",
        "low_coverage_alert",
        "feature_114_alert",
        "prediction_shift_alert",
        "label_free_alert",
    ]

    component_summary = (
        df.groupby("period")[components]
        .sum()
        .astype(int)
    )

    # Daily performance summary.
    performance = (
        df.groupby("period")
        .agg(
            days=("date", "count"),
            total_samples=("samples_ground_truth", "sum"),
            mean_daily_rmse=("rmse", "mean"),
            median_daily_rmse=("rmse", "median"),
            mean_daily_mae=("mae", "mean"),
            alert_days=("label_free_alert", "sum"),
        )
        .round(6)
    )

    # Alert confusion matrix.
    confusion = pd.DataFrame(
        {
            "Predicted alert": [tp, fp],
            "No alert": [fn, tn],
        },
        index=["Actual post-drift", "Actual pre-drift"],
    )

    # Compose research report.
    lines = [
        "# Label-Free Degradation Diagnosis: Retrospective Evaluation",
        "",
        "## 1. Research objective",
        "",
        (
            "Evaluate whether feature-level monitoring, missingness "
            "indicators and prediction-distribution monitoring can "
            "identify post-event degradation without using target labels "
            "during the monitoring stage."
        ),
        "",
        "## 2. Experimental protocol",
        "",
        "- Stage A generated daily indicators without loading target labels.",
        "- Stage B joined the saved indicators with retrospective ground-truth performance.",
        "- The alert rule was evaluated using the existing saved daily results.",
        "- The evaluation covers the available pre-event validation and post-event periods.",
        "",
        "## 3. Alert detection performance",
        "",
        f"- True positives: **{tp}**",
        f"- False positives: **{fp}**",
        f"- False negatives: **{fn}**",
        f"- True negatives: **{tn}**",
        f"- Post-event detection rate: **{detection_rate:.3f}**",
        f"- Pre-event false alarm rate: **{false_alarm_rate:.3f}**",
        f"- Alert precision: **{precision:.3f}**",
        "",
        "### Confusion matrix",
        "",
        confusion.to_markdown(),
        "",
        "## 4. Component-wise alert counts",
        "",
        component_summary.to_markdown(),
        "",
        "## 5. Daily performance by period",
        "",
        performance.to_markdown(),
        "",
        "## 6. Interpretation",
        "",
        (
            f"The combined label-free rule detected {tp} of {tp + fn} "
            f"post-event days. It also generated {fp} false alerts across "
            f"{fp + tn} pre-event validation days."
        ),
        "",
        (
            "The component results show which monitoring signals "
            "contributed to the combined alert. Multiple indicators may "
            "respond to the same underlying distribution shift; their "
            "alert counts should not be interpreted as independent evidence."
        ),
        "",
        "## 7. Research limitations",
        "",
        "- The pre-event validation period contains only seven days.",
        "- The observed false alarm rate is therefore estimated from a small reference period.",
        "- Prediction-distribution shift does not directly establish performance degradation.",
        "- Prediction standard deviation measures dispersion, not predictive uncertainty.",
        "- The retrospective comparison establishes association, not causality.",
        "- The results do not establish generalization to other datasets or deployment settings.",
        "- Alert thresholds require independent validation before operational use.",
        "",
        "## 8. Conclusion",
        "",
        (
            "The experiment provides initial evidence that label-free "
            "monitoring indicators can identify the observed post-event "
            "degradation in this dataset. However, the limited pre-event "
            "evaluation window and observed false alarms mean that "
            "additional validation is necessary before claiming robust "
            "general-purpose detection."
        ),
        "",
        "---",
        "",
        "Generated from the preserved Stage B evaluation CSV.",
    ]

    report = "\n".join(lines) + "\n"

    OUTPUT_FILE.write_text(report, encoding="utf-8")

    print("\nSummary generated successfully.")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Size: {OUTPUT_FILE.stat().st_size:,} bytes")
    print("\nConfusion matrix:")
    print(confusion)
    print("\nReport saved without rerunning Stage A or Stage B.")


if __name__ == "__main__":
    main()
