
from pathlib import Path

import pandas as pd


# ============================================================
# DRIFTDOC: LABEL-FREE COMPONENT ABLATION - V2
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "reports"
    / "label_free_diagnosis_evaluation.csv"
)

OUTPUT_CSV = (
    PROJECT_ROOT
    / "reports"
    / "label_free_component_ablation_v2.csv"
)

OUTPUT_MD = (
    PROJECT_ROOT
    / "reports"
    / "label_free_component_ablation_v2.md"
)

COMPONENTS = {
    "missingness_only": "missingness_alert",
    "low_coverage_only": "low_coverage_alert",
    "feature_114_only": "feature_114_alert",
    "prediction_shift_only": "prediction_shift_alert",
    "combined_alert": "label_free_alert",
}


def calculate_metrics(actual, predicted):

    actual = pd.Series(actual).astype(bool).reset_index(drop=True)
    predicted = pd.Series(predicted).astype(bool).reset_index(drop=True)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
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


def convert_boolean(series):

    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
    }

    converted = series.astype(str).str.strip().str.lower().map(mapping)

    if converted.isna().any():
        raise ValueError(
            f"Unexpected boolean values in column: {series.name}"
        )

    return converted.astype(bool)


def main():

    print("=" * 65)
    print("DRIFTDOC: LABEL-FREE COMPONENT ABLATION V2")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Check files
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_FILE}"
        )

    if OUTPUT_CSV.exists() or OUTPUT_MD.exists():
        raise FileExistsError(
            "V2 output already exists. "
            "Preserving existing results; refusing to overwrite."
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "period",
        "rmse",
        *COMPONENTS.values(),
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # --------------------------------------------------------
    # 2. Normalize period labels
    # --------------------------------------------------------

    df["period"] = (
        df["period"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    pre = df[
        df["period"].str.contains("pre", na=False)
    ].copy()

    post = df[
        df["period"].str.contains("post", na=False)
    ].copy()

    if len(pre) == 0 or len(post) == 0:
        raise ValueError(
            "Could not identify both pre-event and post-event rows. "
            f"Found periods: {df['period'].value_counts().to_dict()}"
        )

    if len(pre) != 7 or len(post) != 46:
        print("WARNING: Unexpected period counts.")
        print(f"Pre-event rows: {len(pre)}")
        print(f"Post-event rows: {len(post)}")

    # --------------------------------------------------------
    # 3. Convert component alerts to boolean
    # --------------------------------------------------------

    for column in COMPONENTS.values():
        df[column] = convert_boolean(df[column])

    pre = df[df["period"].str.contains("pre", na=False)].copy()
    post = df[df["period"].str.contains("post", na=False)].copy()

    # --------------------------------------------------------
    # 4. Define actual degradation using fixed 2-sigma rule
    # --------------------------------------------------------

    reference_mean = pre["rmse"].mean()
    reference_std = pre["rmse"].std()

    threshold = reference_mean + (2 * reference_std)

    df["actual_degraded"] = df["rmse"] > threshold

    pre = df[df["period"].str.contains("pre", na=False)].copy()
    post = df[df["period"].str.contains("post", na=False)].copy()

    print("\nREFERENCE")
    print(f"Pre-event days: {len(pre)}")
    print(f"Post-event days: {len(post)}")
    print(f"Reference RMSE mean: {reference_mean:.6f}")
    print(f"Reference RMSE std: {reference_std:.6f}")
    print(f"Degradation threshold: {threshold:.6f}")

    print("\nACTUAL DEGRADATION COUNTS")
    print(
        df.groupby("period")["actual_degraded"]
        .sum()
        .to_string()
    )

    # --------------------------------------------------------
    # 5. Evaluate each component
    # --------------------------------------------------------

    evaluation_sets = {
        "full_period": df,
        "post_event_only": post,
    }

    results = []

    for evaluation_name, evaluation_df in evaluation_sets.items():

        if evaluation_df.empty:
            raise ValueError(
                f"Evaluation set is empty: {evaluation_name}"
            )

        actual = evaluation_df["actual_degraded"]

        for component_name, alert_column in COMPONENTS.items():

            predicted = evaluation_df[alert_column]

            metrics = calculate_metrics(actual, predicted)

            result = {
                "evaluation_period": evaluation_name,
                "component": component_name,
                "days_evaluated": len(evaluation_df),
                "degraded_days": int(actual.sum()),
                **metrics,
            }

            results.append(result)

    results_df = pd.DataFrame(results)

    # --------------------------------------------------------
    # 6. Display results
    # --------------------------------------------------------

    print("\nABLATION RESULTS")

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # 7. Save CSV
    # --------------------------------------------------------

    results_df.to_csv(OUTPUT_CSV, index=False)

    # --------------------------------------------------------
    # 8. Build Markdown research report
    # --------------------------------------------------------

    report = []

    report.append("# DriftDoc: Label-Free Component Ablation")
    report.append("")
    report.append("## 1. Research Objective")
    report.append("")
    report.append(
        "This experiment evaluates the individual contribution "
        "of label-free monitoring components to retrospective "
        "actual degradation detection."
    )

    report.append("")
    report.append("## 2. Experimental Protocol")
    report.append("")
    report.append(f"- Pre-event reference days: {len(pre)}")
    report.append(f"- Post-event monitoring days: {len(post)}")
    report.append(f"- Reference RMSE mean: {reference_mean:.6f}")
    report.append(f"- Reference RMSE standard deviation: {reference_std:.6f}")
    report.append(f"- Actual degradation threshold: {threshold:.6f}")
    report.append(
        "- Actual degradation definition: daily RMSE > "
        "pre-event mean + 2 × pre-event sample standard deviation."
    )
    report.append(
        "- The same retrospective degradation threshold is "
        "used for every component."
    )

    report.append("")
    report.append("## 3. Actual Degradation Distribution")
    report.append("")
    report.append(
        f"- Pre-event degraded days: "
        f"{int(pre['actual_degraded'].sum())}/{len(pre)}"
    )
    report.append(
        f"- Post-event degraded days: "
        f"{int(post['actual_degraded'].sum())}/{len(post)}"
    )

    report.append("")
    report.append("## 4. Component Ablation Results")
    report.append("")
    report.append(
        results_df.to_markdown(
            index=False,
            floatfmt=".4f"
        )
    )

    report.append("")
    report.append("## 5. Interpretation")

    report.append("")
    report.append(
        "Each component is evaluated independently against "
        "the same actual degradation labels."
    )

    report.append(
        "The full-period evaluation includes both pre-event "
        "and post-event days. The post-event-only evaluation "
        "measures detection among post-event observations, "
        "but contains no non-degraded post-event days if all "
        "post-event days exceed the selected threshold."
    )

    report.append("")
    report.append(
        "A component with identical metrics to another component "
        "may produce overlapping alerts on this dataset. "
        "This does not establish that the components are "
        "universally redundant."
    )

    report.append("")
    report.append(
        "The results are retrospective and dataset-specific. "
        "They do not establish causal contribution or "
        "generalization to unseen datasets."
    )

    report.append("")
    report.append("## 6. Limitations")
    report.append("")
    report.append(
        "- Only seven pre-event reference days are available."
    )
    report.append(
        "- Daily observations may not be statistically independent."
    )
    report.append(
        "- The 2-sigma threshold is a chosen retrospective "
        "operational definition, not a universal degradation boundary."
    )
    report.append(
        "- Ablation metrics do not by themselves establish "
        "the value of combining components in other environments."
    )

    report.append("")
    report.append("## 7. Output Files")
    report.append("")
    report.append(f"- CSV: `{OUTPUT_CSV.name}`")
    report.append(f"- Report: `{OUTPUT_MD.name}`")

    OUTPUT_MD.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\nNew files saved:")
    print(OUTPUT_CSV)
    print(OUTPUT_MD)


if __name__ == "__main__":
    main()
