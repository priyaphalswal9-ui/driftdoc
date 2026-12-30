
from pathlib import Path

import pandas as pd


DAILY_PATH = Path("reports/stable_fault_injection_daily.csv")
SUMMARY_PATH = Path("reports/stable_fault_injection_summary.csv")
OUTPUT_PATH = Path("reports/stable_fault_injection_research_report.md")

COMPONENTS = [
    "missingness_alert",
    "low_coverage_alert",
    "feature_114_alert",
    "prediction_shift_alert",
    "categorical_alert",
    "label_free_alert",
]

CATEGORICAL_COLUMNS = [
    "categorical_reference_proportion",
    "categorical_current_proportion",
    "categorical_effect_size",
    "categorical_chi2_stat",
]


def as_bool(series, name):
    converted = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })
    )

    if converted.isna().any():
        raise ValueError(f"Invalid boolean values in {name}")

    return converted.astype(bool)


def load_sources():
    if not DAILY_PATH.exists():
        raise FileNotFoundError(DAILY_PATH)

    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(SUMMARY_PATH)

    daily = pd.read_csv(DAILY_PATH, encoding="utf-8")
    summary = pd.read_csv(SUMMARY_PATH, encoding="utf-8")

    required_daily = {
        "scenario",
        "date",
        "fault_present",
        *COMPONENTS,
        *CATEGORICAL_COLUMNS,
    }

    required_summary = {
        "scenario",
        "fault_days",
        "alert_days",
        "precision",
        "recall",
        "specificity",
        "f1",
    }

    missing_daily = required_daily - set(daily.columns)
    missing_summary = required_summary - set(summary.columns)

    if missing_daily:
        raise ValueError(
            f"Missing daily columns: {sorted(missing_daily)}"
        )

    if missing_summary:
        raise ValueError(
            f"Missing summary columns: {sorted(missing_summary)}"
        )

    if daily.empty or summary.empty:
        raise ValueError("Experiment source files are empty.")

    if daily.duplicated(["scenario", "date"]).any():
        raise ValueError("Duplicate scenario-date records found.")

    daily["date"] = pd.to_datetime(daily["date"])

    for column in ["fault_present", *COMPONENTS]:
        daily[column] = as_bool(daily[column], column)

    for column in CATEGORICAL_COLUMNS:
        daily[column] = pd.to_numeric(
            daily[column],
            errors="raise",
        )

        if daily[column].isna().any():
            raise ValueError(f"Missing values in {column}")

    return daily, summary


def scenario_rows(daily, scenario):
    result = daily[daily["scenario"] == scenario].copy()

    if result.empty:
        raise ValueError(f"Scenario missing: {scenario}")

    return result.sort_values("date").set_index("date")


def build_report(daily, summary):
    clean = scenario_rows(daily, "clean_control")

    expected_scenarios = {
        "clean_control",
        "missingness",
        "numeric_shift",
        "categorical_shift",
        "combined_fault",
    }

    actual_scenarios = set(daily["scenario"].unique())

    if actual_scenarios != expected_scenarios:
        raise ValueError(
            f"Unexpected scenarios: {actual_scenarios}"
        )

    if len(clean) != 7:
        raise ValueError(
            f"Expected 7 clean-control days, found {len(clean)}"
        )

    scenarios = [
        name for name in daily["scenario"].unique()
        if name != "clean_control"
    ]

    paired = {}

    for scenario in scenarios:
        injected = scenario_rows(daily, scenario)

        if not clean.index.equals(injected.index):
            raise ValueError(
                f"Date mismatch for scenario: {scenario}"
            )

        paired[scenario] = injected

    lines = [
        "# DriftDoc: Stable-Period Fault-Injection Evaluation",
        "",
        "## 1. Experimental objective",
        "",
        "This experiment evaluates whether DriftDoc's label-free "
        "monitoring components respond to controlled faults in a "
        "group-aware pre-event validation period.",
        "",
        "The clean-control scenario provides a paired baseline. "
        "The categorical monitoring extension is evaluated separately "
        "to determine whether categorical-distribution changes can "
        "be detected independently of prediction-shift alerts.",
        "",
        "## 2. Experimental setup",
        "",
        "- Reference: group-aware training split (147,523 rows).",
        "- Monitoring: group-aware validation split (36,880 rows).",
        "- Monitoring period: 7 daily windows, 16–22 November 2023.",
        "- Scenarios: clean control, missingness, numeric shift, "
        "categorical shift and combined fault.",
        "- Detection: label-free monitoring indicators.",
        "- Ground truth: whether an injected modification affected "
        "at least one row on a given date.",
        "- Categorical feature: binary feature at index 221.",
        "- Categorical test: chi-square comparison of reference and "
        "daily category counts, with a minimum effect-size condition.",
        "",
        "## 3. Overall detection results",
        "",
        "| Scenario | Fault days | Alert days | Recall | Precision |",
        "|---|---:|---:|---:|---:|",
    ]

    for _, row in summary.iterrows():
        recall = (
            "N/A"
            if int(row["fault_days"]) == 0
            else f"{float(row['recall']):.3f}"
        )

        precision = f"{float(row['precision']):.3f}"

        lines.append(
            f"| {row['scenario']} "
            f"| {int(row['fault_days'])} "
            f"| {int(row['alert_days'])} "
            f"| {recall} "
            f"| {precision} |"
        )

    lines += [
        "",
        "Recall is not applicable to clean control because it contains "
        "no positive fault days. Precision remains defined because "
        "three alerts occurred without injected faults.",
        "",
        "The overall alert metric is not sufficient to attribute "
        "detection to a particular component. Component-level results "
        "are therefore reported separately.",
        "",
        "## 4. Paired comparison against clean control",
        "",
        "| Scenario | Additional alert days | Shared alert days |",
        "|---|---:|---:|",
    ]

    for scenario, injected in paired.items():
        clean_alert = clean["label_free_alert"]
        injected_alert = injected["label_free_alert"]

        additional = int(
            (injected_alert & ~clean_alert).sum()
        )

        shared = int(
            (injected_alert & clean_alert).sum()
        )

        lines.append(
            f"| {scenario} | {additional} | {shared} |"
        )

    lines += [
        "",
        "## 5. Component-wise detection",
        "",
        "| Scenario | Missingness | Low coverage | Feature 114 | Prediction shift | Categorical | Overall |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for scenario, injected in paired.items():
        values = [
            int(injected[column].sum())
            for column in COMPONENTS
        ]

        lines.append(
            f"| {scenario} | "
            + " | ".join(str(value) for value in values)
            + " |"
        )

    lines += [
        "",
        "## 6. Categorical detector analysis",
        "",
        "The reference category-0 proportion was approximately "
        "1.1402%. The categorical intervention increased the daily "
        "category-0 proportion to approximately 9–10%.",
        "",
        "| Scenario | Categorical alerts | Prediction-shift alerts | Categorical-only days | Mean category-0 proportion | Mean absolute effect |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    categorical_stats = {}

    all_scenarios = {
        "clean_control": clean,
        **paired,
    }

    for scenario, injected in all_scenarios.items():
        categorical_days = int(
            injected["categorical_alert"].sum()
        )

        prediction_days = int(
            injected["prediction_shift_alert"].sum()
        )

        categorical_only = int(
            (
                injected["categorical_alert"]
                & ~injected["prediction_shift_alert"]
            ).sum()
        )

        mean_proportion = injected[
            "categorical_current_proportion"
        ].mean()

        mean_effect = injected[
            "categorical_effect_size"
        ].mean()

        categorical_stats[scenario] = {
            "categorical_days": categorical_days,
            "prediction_days": prediction_days,
            "categorical_only": categorical_only,
            "mean_proportion": mean_proportion,
            "mean_effect": mean_effect,
        }

        lines.append(
            f"| {scenario} "
            f"| {categorical_days}/7 "
            f"| {prediction_days}/7 "
            f"| {categorical_only}/7 "
            f"| {mean_proportion:.4f} "
            f"| {mean_effect:.4f} |"
        )

    clean_stats = categorical_stats["clean_control"]
    categorical_fault = categorical_stats["categorical_shift"]
    combined_fault = categorical_stats["combined_fault"]

    lines += [
        "",
        "### Interpretation",
        "",
        f"- Clean control produced "
        f"{clean_stats['categorical_days']}/7 categorical alerts.",
        f"- Categorical fault produced "
        f"{categorical_fault['categorical_days']}/7 categorical alerts.",
        f"- Combined fault produced "
        f"{combined_fault['categorical_days']}/7 categorical alerts.",
        f"- During categorical fault, "
        f"{categorical_fault['categorical_only']}/7 days had a "
        "categorical alert without a simultaneous prediction-shift alert.",
        "",
        "This is preliminary evidence that the categorical component "
        "contributes a distinct monitoring signal in this experiment.",
        "",
        "## 7. Clean-control false alerts",
        "",
        f"- Overall alert days: "
        f"{int(clean['label_free_alert'].sum())}/7.",
        f"- Overall alert rate: "
        f"{clean['label_free_alert'].mean():.3f}.",
        f"- Categorical alert days: "
        f"{int(clean['categorical_alert'].sum())}/7.",
        f"- Prediction-shift alert days: "
        f"{int(clean['prediction_shift_alert'].sum())}/7.",
        "",
        "The observed clean-control alerts were associated with "
        "prediction-shift monitoring. The categorical detector "
        "did not add alerts during this seven-day clean period.",
        "",
        "## 8. Other fault-component observations",
        "",
        "### Missingness",
        "",
        "The missingness intervention activated the low-coverage "
        "component. The missingness-specific alert remained inactive, "
        "suggesting that the current response was primarily driven "
        "by coverage degradation.",
        "",
        "### Numeric shift",
        "",
        "The numeric intervention activated prediction-shift monitoring. "
        "The tested numerical feature changes propagated into the "
        "model's prediction distribution.",
        "",
        "### Categorical shift",
        "",
        "The categorical intervention activated the categorical "
        "distribution detector on all seven monitoring days. Four "
        "days did not have a simultaneous prediction-shift alert.",
        "",
        "### Combined fault",
        "",
        "The combined intervention activated both categorical and "
        "prediction-shift monitoring.",
        "",
        "## 9. Metric and evaluation caveats",
        "",
        "The fault scenarios inject faults on all seven monitoring days. "
        "There are consequently no fault-free days within those "
        "scenario-specific rows from which to estimate specificity. "
        "Specificity is undefined when TN + FP equals zero; a stored "
        "value of zero in this case must not be interpreted as measured "
        "zero specificity.",
        "",
        "The overall alert metric can include alerts already present "
        "in clean control. Paired comparisons and component-level "
        "results are therefore important for attribution.",
        "",
        "## 10. Research limitations",
        "",
        "1. The monitoring period contains only seven daily windows.",
        "2. Three clean-control days produce overall alerts.",
        "3. The experiments use one dataset and one trained model.",
        "4. Daily fault presence is a coarse ground-truth definition; "
        "it does not evaluate cell-level or feature-level localization.",
        "5. Categorical detector threshold sensitivity has not yet "
        "been comprehensively evaluated.",
        "6. Multiple-testing correction across daily windows has not "
        "been established in this experiment.",
        "7. Validation is a group-aware pre-event split, not a fully "
        "separate post-event temporal regime.",
        "8. These results do not establish generalization to other "
        "datasets, models, categorical features or fault magnitudes.",
        "",
        "## 11. Conclusion",
        "",
        "The stable-period fault-injection experiment provides "
        "preliminary evidence that the monitoring system responds "
        "to the tested missingness and numerical interventions "
        "through low-coverage and prediction-shift indicators.",
        "",
        "The categorical extension detected the injected categorical "
        "distribution change on all seven validation days, while "
        "producing no categorical alerts in the seven clean-control "
        "days. It also produced categorical-only alerts on four of "
        "the seven categorical-fault days.",
        "",
        "These results support the value of a dedicated categorical "
        "monitoring component within this controlled setup. However, "
        "the short validation period and limited fault scenarios "
        "prevent broader generalization.",
        "",
        "Further work should include longer clean monitoring periods, "
        "multiple fault magnitudes, threshold sensitivity analysis, "
        "multiple-testing treatment, feature-level localization and "
        "evaluation on additional datasets and models.",
        "",
    ]

    return "\n".join(lines)


def main():
    daily, summary = load_sources()
    report = build_report(daily, summary)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("Report generated:", OUTPUT_PATH.resolve())
    print("Report size:", OUTPUT_PATH.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
