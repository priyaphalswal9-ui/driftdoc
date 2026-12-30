
from pathlib import Path
import pandas as pd
import numpy as np


# ============================================================
# DRIFTDOC: DEGRADATION THRESHOLD SENSITIVITY ANALYSIS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"

INPUT_FILE = REPORTS_DIR / "label_free_diagnosis_evaluation.csv"

OUTPUT_CSV = REPORTS_DIR / "label_free_threshold_sensitivity_v1.csv"
OUTPUT_MD = REPORTS_DIR / "label_free_threshold_sensitivity_analysis_v1.md"

SIGMA_LEVELS = [1.5, 2.0, 2.5, 3.0]


def safe_divide(a, b):
    return a / b if b != 0 else 0.0


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)

    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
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


def format_table(dataframe):
    return dataframe.to_string(index=False)


def main():

    print("=" * 65)
    print("DRIFTDOC: THRESHOLD SENSITIVITY ANALYSIS")
    print("=" * 65)

    # Prevent accidental overwriting of previous research outputs.
    if OUTPUT_CSV.exists() or OUTPUT_MD.exists():
        raise FileExistsError(
            "One or more output files already exist. "
            "Preserve existing results before proceeding."
        )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "date",
        "period",
        "rmse",
        "label_free_alert",
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["date"] = pd.to_datetime(df["date"])
    df["rmse"] = pd.to_numeric(df["rmse"], errors="raise")

    def parse_bool(value):
        if isinstance(value, (bool, np.bool_)):
            return bool(value)

        if isinstance(value, (int, np.integer)):
            return bool(value)

        return str(value).strip().lower() in {
            "true", "1", "yes"
        }

    df["label_free_alert"] = (
        df["label_free_alert"].apply(parse_bool)
    )

    pre = df[df["period"] == "pre-drift-validation"].copy()
    post = df[df["period"] == "post-drift"].copy()

    if len(pre) == 0 or len(post) == 0:
        raise ValueError(
            "Expected pre-drift-validation and post-drift periods."
        )

    if df["rmse"].isna().any():
        raise ValueError("RMSE contains missing values.")

    reference_mean = pre["rmse"].mean()
    reference_std = pre["rmse"].std(ddof=1)

    if not np.isfinite(reference_std):
        raise ValueError("Reference RMSE standard deviation is invalid.")

    print(f"\nPre-event days: {len(pre)}")
    print(f"Post-event days: {len(post)}")
    print(f"Reference RMSE mean: {reference_mean:.6f}")
    print(f"Reference RMSE std: {reference_std:.6f}")

    results = []

    for sigma in SIGMA_LEVELS:

        threshold = reference_mean + sigma * reference_std

        evaluated = df.copy()
        evaluated["actual_degraded"] = (
            evaluated["rmse"] > threshold
        )

        # Full-period evaluation
        full_metrics = calculate_metrics(
            evaluated["actual_degraded"],
            evaluated["label_free_alert"],
        )

        # Post-event-only evaluation
        post_eval = evaluated[
            evaluated["period"] == "post-drift"
        ]

        post_metrics = calculate_metrics(
            post_eval["actual_degraded"],
            post_eval["label_free_alert"],
        )

        results.append({
            "sigma": sigma,
            "threshold": threshold,
            "post_degraded_days": int(
                post_eval["actual_degraded"].sum()
            ),
            "post_alert_days": int(
                post_eval["label_free_alert"].sum()
            ),
            "full_TP": full_metrics["TP"],
            "full_FP": full_metrics["FP"],
            "full_FN": full_metrics["FN"],
            "full_TN": full_metrics["TN"],
            "full_precision": full_metrics["precision"],
            "full_recall": full_metrics["recall"],
            "full_specificity": full_metrics["specificity"],
            "full_f1": full_metrics["f1"],
            "post_TP": post_metrics["TP"],
            "post_FP": post_metrics["FP"],
            "post_FN": post_metrics["FN"],
            "post_TN": post_metrics["TN"],
            "post_precision": post_metrics["precision"],
            "post_recall": post_metrics["recall"],
            "post_specificity": post_metrics["specificity"],
            "post_f1": post_metrics["f1"],
        })

    results_df = pd.DataFrame(results)

    # Save independent summary CSV.
    results_df.to_csv(OUTPUT_CSV, index=False)

    # Generate Markdown report.
    lines = [
        "# DriftDoc: Degradation Threshold Sensitivity Analysis",
        "",
        "## 1. Research question",
        "",
        "How sensitive are retrospective degradation classification "
        "results to the choice of the RMSE degradation threshold?",
        "",
        "## 2. Methodology",
        "",
        "Threshold = Pre-event mean daily RMSE + k × pre-event "
        "daily RMSE standard deviation.",
        "",
        f"- Pre-event reference days: {len(pre)}",
        f"- Post-event evaluation days: {len(post)}",
        f"- Reference RMSE mean: {reference_mean:.6f}",
        f"- Reference RMSE standard deviation: {reference_std:.6f}",
        "",
        "The label-free alert indicators were held fixed. "
        "Only the retrospective RMSE threshold was changed.",
        "",
        "## 3. Threshold comparison",
        "",
        "| Sigma | Threshold | Degraded days | TP | FP | FN | TN | "
        "Precision | Recall | Specificity | F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in results_df.iterrows():
        lines.append(
            f"| {row['sigma']:.1f} "
            f"| {row['threshold']:.6f} "
            f"| {row['post_degraded_days']}/{len(post)} "
            f"| {row['post_TP']} "
            f"| {row['post_FP']} "
            f"| {row['post_FN']} "
            f"| {row['post_TN']} "
            f"| {row['post_precision']:.4f} "
            f"| {row['post_recall']:.4f} "
            f"| {row['post_specificity']:.4f} "
            f"| {row['post_f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Full-period classification",
        "",
        "| Sigma | TP | FP | FN | TN | Precision | Recall | "
        "Specificity | F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for _, row in results_df.iterrows():
        lines.append(
            f"| {row['sigma']:.1f} "
            f"| {row['full_TP']} "
            f"| {row['full_FP']} "
            f"| {row['full_FN']} "
            f"| {row['full_TN']} "
            f"| {row['full_precision']:.4f} "
            f"| {row['full_recall']:.4f} "
            f"| {row['full_specificity']:.4f} "
            f"| {row['full_f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 5. Interpretation guidance",
        "",
        "- Higher sigma produces a higher degradation threshold.",
        "- A higher threshold can reduce the number of days "
        "classified as degraded.",
        "- Recall measures the proportion of threshold-defined "
        "degraded days detected by label-free alerts.",
        "- Precision measures how many alerts correspond to "
        "threshold-defined degraded days.",
        "- Specificity measures how many non-degraded days "
        "were correctly not alerted.",
        "",
        "Compare all metrics together. Do not select a threshold "
        "only because it produces the highest F1-score.",
        "",
        "## 6. Limitations",
        "",
        "- The reference period contains only seven pre-event days.",
        "- Mean plus k standard deviations is an exploratory "
        "thresholding method.",
        "- The alert rule remains unchanged across thresholds.",
        "- Daily observations may exhibit temporal dependence.",
        "- This is retrospective sensitivity analysis, not "
        "independent external validation.",
        "- Threshold-defined degradation is an operational "
        "evaluation definition, not an absolute ground truth.",
        "",
        "## 7. Output artifacts",
        "",
        f"- `{OUTPUT_CSV.name}`",
        f"- `{OUTPUT_MD.name}`",
        "",
        "The original Stage A, Stage B and previous degradation "
        "classification files were not modified.",
    ])

    OUTPUT_MD.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\nTHRESHOLD COMPARISON")
    print(
        results_df[
            [
                "sigma",
                "threshold",
                "post_degraded_days",
                "post_TP",
                "post_FP",
                "post_FN",
                "post_TN",
                "post_precision",
                "post_recall",
                "post_specificity",
                "post_f1",
            ]
        ].to_string(index=False)
    )

    print("\nNew files saved:")
    print(OUTPUT_CSV)
    print(OUTPUT_MD)

    print("\nOriginal research files remain untouched.")


if __name__ == "__main__":
    main()
