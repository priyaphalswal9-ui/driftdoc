
from pathlib import Path

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"

OUTPUT_PATH = REPORTS_DIR / "delayed_feedback_research_report.md"


# ============================================================
# SOURCE REPORTS
# ============================================================

SOURCE_FILES = {
    "daily": "delayed_feedback_sensitivity_daily_group_aware.csv",
    "summary": "delayed_feedback_sensitivity_summary_group_aware.csv",
    "bootstrap": "delayed_feedback_bootstrap_summary.csv",
    "bootstrap_distributions": "delayed_feedback_bootstrap_distributions.csv",
    "block_sensitivity": "delayed_feedback_block_sensitivity_summary.csv",
    "point_estimates": "delayed_feedback_block_sensitivity_point_estimates.csv",
}

EXPECTED_DELAYS = {0, 1, 3, 7}
EXPECTED_BLOCK_LENGTHS = {3, 7, 14}
EXPECTED_BOOTSTRAP_REPETITIONS = 10_000


# ============================================================
# MARKDOWN TABLE GENERATOR
# ============================================================

def markdown_table(df, columns=None, digits=6):

    if columns is not None:
        df = df[columns]

    output = [
        "| " + " | ".join(map(str, df.columns)) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]

    for _, row in df.iterrows():

        values = []

        for column in df.columns:

            value = row[column]

            if pd.isna(value):
                values.append("")

            elif pd.api.types.is_integer_dtype(df[column]):
                values.append(str(int(value)))

            elif pd.api.types.is_float_dtype(df[column]):
                values.append(f"{float(value):.{digits}f}")

            else:
                values.append(str(value))

        output.append("| " + " | ".join(values) + " |")

    return "\n".join(output)


# ============================================================
# LOAD SOURCE REPORTS
# ============================================================

def load_sources():

    data = {}

    for key, filename in SOURCE_FILES.items():

        path = REPORTS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Required source report is missing: {path}"
            )

        data[key] = pd.read_csv(path)

        print(f"Loaded {filename}: {data[key].shape}")

    return data


# ============================================================
# VALIDATE SOURCE DATA
# ============================================================

def require_columns(df, columns, source_name):

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{source_name} is missing columns: {sorted(missing)}"
        )


def validate_sources(data):

    daily = data["daily"]
    summary = data["summary"]
    bootstrap = data["bootstrap"]
    bootstrap_dist = data["bootstrap_distributions"]
    block = data["block_sensitivity"]
    points = data["point_estimates"]

    require_columns(
        daily,
        [
            "date",
            "label_delay_days",
            "samples",
            "rolling_improved",
            "rolling_better_than_fixed",
            "rolling_correction",
        ],
        "Daily report",
    )

    require_columns(
        summary,
        [
            "label_delay_days",
            "evaluation_days",
            "evaluation_samples",
            "original_rmse",
            "fixed_rmse",
            "rolling_rmse",
            "rolling_rmse_improvement",
            "rolling_vs_fixed_rmse_improvement",
            "original_mae",
            "fixed_mae",
            "rolling_mae",
            "rolling_mae_improvement",
        ],
        "Summary report",
    )

    require_columns(
        bootstrap,
        [
            "comparison",
            "point_estimate",
            "ci_95_lower",
            "ci_95_upper",
            "probability_positive",
        ],
        "Bootstrap summary",
    )

    require_columns(
        bootstrap_dist,
        ["bootstrap_iteration"],
        "Bootstrap distributions",
    )

    require_columns(
        block,
        [
            "block_length_days",
            "comparison",
            "point_estimate",
            "ci_95_lower",
            "ci_95_upper",
            "probability_positive",
        ],
        "Block sensitivity",
    )

    require_columns(
        points,
        [
            "label_delay_days",
            "original_period_recovery",
            "original_period_rolling_vs_fixed",
        ],
        "Point estimates",
    )

    if set(daily["label_delay_days"].unique()) != EXPECTED_DELAYS:
        raise ValueError("Unexpected delay values in daily report.")

    if daily.duplicated(["date", "label_delay_days"]).any():
        raise ValueError("Duplicate date-delay observations found.")

    daily["date"] = pd.to_datetime(
        daily["date"],
        utc=True,
        errors="raise",
    )

    if daily["date"].nunique() != 32:
        raise ValueError("Expected exactly 32 evaluation dates.")

    if len(daily) != 128:
        raise ValueError("Expected 128 daily observations.")

    date_sets = [
        set(group["date"])
        for _, group in daily.groupby("label_delay_days")
    ]

    if not all(dates == date_sets[0] for dates in date_sets):
        raise ValueError("Evaluation dates differ across delay settings.")

    if set(summary["label_delay_days"]) != EXPECTED_DELAYS:
        raise ValueError("Summary delay values are inconsistent.")

    if summary["label_delay_days"].duplicated().any():
        raise ValueError("Duplicate delay entries in summary.")

    if set(points["label_delay_days"]) != EXPECTED_DELAYS:
        raise ValueError("Point-estimate delay values are inconsistent.")

    if points["label_delay_days"].duplicated().any():
        raise ValueError("Duplicate delay entries in point estimates.")

    if len(bootstrap) != 9:
        raise ValueError("Expected 9 paired-bootstrap comparisons.")

    if bootstrap["comparison"].duplicated().any():
        raise ValueError("Duplicate bootstrap comparisons found.")

    if len(bootstrap_dist) != EXPECTED_BOOTSTRAP_REPETITIONS:
        raise ValueError("Unexpected bootstrap distribution count.")

    if bootstrap_dist["bootstrap_iteration"].nunique() != EXPECTED_BOOTSTRAP_REPETITIONS:
        raise ValueError("Bootstrap iteration identifiers are not unique.")

    if set(block["block_length_days"].unique()) != EXPECTED_BLOCK_LENGTHS:
        raise ValueError("Expected block lengths 3, 7 and 14 days.")

    if len(block) != 27:
        raise ValueError("Expected 27 block-sensitivity comparisons.")

    if block.duplicated(["block_length_days", "comparison"]).any():
        raise ValueError("Duplicate block-sensitivity comparisons found.")

    comparisons_per_block = block.groupby(
        "block_length_days"
    )["comparison"].nunique()

    if not comparisons_per_block.eq(9).all():
        raise ValueError("Each block length must contain 9 comparisons.")

    numeric_frames = [
        summary.select_dtypes(include="number"),
        bootstrap.select_dtypes(include="number"),
        block.select_dtypes(include="number"),
    ]

    for frame in numeric_frames:

        if frame.isna().any().any():
            raise ValueError("Unexpected missing numeric values.")

        if not frame.map(lambda x: pd.notna(x) and abs(x) != float("inf")).all().all():
            raise ValueError("Non-finite numeric values found.")

    if not bootstrap["probability_positive"].between(0, 1).all():
        raise ValueError("Invalid bootstrap probabilities.")

    if not block["probability_positive"].between(0, 1).all():
        raise ValueError("Invalid block-sensitivity probabilities.")

    print("\nSource validation passed.")


# ============================================================
# BUILD CONSOLIDATED RESEARCH REPORT
# ============================================================

def build_report(data):

    daily = data["daily"].copy()
    summary = data["summary"].copy()
    bootstrap = data["bootstrap"].copy()
    block = data["block_sensitivity"].copy()
    points = data["point_estimates"].copy()

    summary = summary.sort_values("label_delay_days")
    bootstrap = bootstrap.sort_values("comparison")

    block = block.sort_values(
        ["block_length_days", "comparison"]
    )

    points = points.sort_values("label_delay_days")

    daily["date"] = pd.to_datetime(
        daily["date"],
        utc=True,
    )

    start_date = daily["date"].min().date()
    end_date = daily["date"].max().date()

    evaluation_days = daily["date"].nunique()

    total_samples = int(
        daily.groupby("date")["samples"].first().sum()
    )

    # --------------------------------------------------------
    # DAILY CONSISTENCY
    # --------------------------------------------------------

    daily_consistency = (
        daily.groupby("label_delay_days")
        .agg(
            evaluation_days=("date", "nunique"),
            rolling_better_than_baseline_days=(
                "rolling_improved", "sum"
            ),
            rolling_better_than_fixed_days=(
                "rolling_better_than_fixed", "sum"
            ),
            mean_rolling_correction=("rolling_correction", "mean"),
            std_rolling_correction=("rolling_correction", "std"),
        )
        .reset_index()
        .sort_values("label_delay_days")
    )

    count_columns = [
        "evaluation_days",
        "rolling_better_than_baseline_days",
        "rolling_better_than_fixed_days",
    ]

    for column in count_columns:
        daily_consistency[column] = daily_consistency[column].astype(int)

    # --------------------------------------------------------
    # TABLE DEFINITIONS
    # --------------------------------------------------------

    summary_table = summary[
        [
            "label_delay_days",
            "evaluation_days",
            "evaluation_samples",
            "original_rmse",
            "fixed_rmse",
            "rolling_rmse",
            "rolling_rmse_improvement",
            "rolling_vs_fixed_rmse_improvement",
            "original_mae",
            "fixed_mae",
            "rolling_mae",
            "rolling_mae_improvement",
        ]
    ]

    bootstrap_table = bootstrap[
        [
            "comparison",
            "point_estimate",
            "ci_95_lower",
            "ci_95_upper",
            "probability_positive",
        ]
    ]

    block_table = block[
        [
            "block_length_days",
            "comparison",
            "point_estimate",
            "ci_95_lower",
            "ci_95_upper",
            "probability_positive",
        ]
    ]

    point_table = points[
        [
            "label_delay_days",
            "original_period_recovery",
            "original_period_rolling_vs_fixed",
        ]
    ]

    # --------------------------------------------------------
    # DERIVED RESULTS
    # --------------------------------------------------------

    recovery_values = summary[
        "rolling_rmse_improvement"
    ].tolist()

    delay_0_rmse = summary.loc[
        summary["label_delay_days"] == 0,
        "rolling_rmse"
    ].iloc[0]

    delay_7_rmse = summary.loc[
        summary["label_delay_days"] == 7,
        "rolling_rmse"
    ].iloc[0]

    delay_penalty = delay_7_rmse - delay_0_rmse

    delay_7_comparison = block[
        (block["block_length_days"] == 14)
        & block["comparison"].str.contains(
            "delay_7_rolling_vs_fixed",
            regex=False,
        )
    ]

    delay_7_interpretation = (
        "The 14-day block interval for the seven-day-delay "
        "rolling-versus-fixed comparison is not available."
    )

    if len(delay_7_comparison) == 1:

        result = delay_7_comparison.iloc[0]

        lower = float(result["ci_95_lower"])
        upper = float(result["ci_95_upper"])

        if lower <= 0 <= upper:

            if upper <= 0.0005:

                delay_7_interpretation = (
                    "At seven-day feedback delay, the 14-day "
                    f"block interval is [{lower:.6f}, {upper:.6f}]. "
                    "It narrowly includes zero and leans toward "
                    "fixed recalibration, but does not establish "
                    "a statistically clear difference."
                )

            else:

                delay_7_interpretation = (
                    "At seven-day feedback delay, the 14-day "
                    f"block interval is [{lower:.6f}, {upper:.6f}] "
                    "and crosses zero. Superiority is not established."
                )

        elif upper < 0:

            delay_7_interpretation = (
                "At seven-day feedback delay, the 14-day block "
                f"interval is [{lower:.6f}, {upper:.6f}], "
                "supporting fixed recalibration over rolling."
            )

        else:

            delay_7_interpretation = (
                "At seven-day feedback delay, the 14-day block "
                f"interval is [{lower:.6f}, {upper:.6f}], "
                "supporting rolling recalibration over fixed."
            )

    # --------------------------------------------------------
    # REPORT CONTENT
    # --------------------------------------------------------

    lines = []

    lines.append("# Delayed-Feedback Sensitivity: Research Results")
    lines.append("")

    lines.append("## 1. Executive Summary")
    lines.append("")

    lines.append(
        "This experiment investigates how delayed access to "
        "ground-truth labels affects rolling bias recalibration "
        "in a post-drift tabular regression setting."
    )

    lines.append("")

    lines.append(
        f"The evaluation covers **{evaluation_days} days**, "
        f"from **{start_date}** to **{end_date}**, "
        f"containing **{total_samples:,} observations**."
    )

    lines.append("")

    lines.append(
        "Across all four tested feedback delays, rolling "
        "recalibration reduces RMSE relative to the frozen "
        "baseline. However, its advantage over fixed "
        "recalibration becomes smaller as feedback delay increases."
    )

    lines.append("")

    lines.append(
        "Bootstrap evidence supports rolling superiority over "
        "fixed recalibration at zero- and one-day delays. "
        "Superiority is not established at three- and seven-day delays."
    )

    lines.append("")

    # --------------------------------------------------------
    # 2. RESEARCH QUESTION
    # --------------------------------------------------------

    lines.append("## 2. Research Question")
    lines.append("")

    lines.append(
        "How does delayed availability of ground-truth labels "
        "influence the effectiveness and uncertainty of rolling "
        "bias recalibration after model performance degradation?"
    )

    lines.append("")

    lines.append("The tested feedback delays are 0, 1, 3 and 7 days.")
    lines.append("")

    # --------------------------------------------------------
    # 3. EXPERIMENTAL PROTOCOL
    # --------------------------------------------------------

    lines.append("## 3. Experimental Protocol")
    lines.append("")

    protocol = [
        "A frozen group-aware baseline model is used.",
        "Initial fixed calibration uses 23-29 November 2023.",
        "The initial fixed correction is +0.165455.",
        "Evaluation runs from 7 December 2023 through 7 January 2024.",
        "Rolling calibration uses the three previous complete days whose labels are available.",
        "At the start of day t, the latest available label date is t minus (delay + 1) days.",
        "The rolling window contains the three complete available days immediately preceding that cutoff.",
        "No current-day or future labels are used.",
        "The experiment is a retrospective simulation of label availability, not a live deployment.",
    ]

    for item in protocol:
        lines.append(f"- {item}")

    lines.append("")
    lines.append(
        "The daily report contains 32 evaluation dates for each "
        "of the four feedback-delay settings."
    )
    lines.append("")

    # --------------------------------------------------------
    # 4. AGGREGATE PERFORMANCE
    # --------------------------------------------------------

    lines.append("## 4. Aggregate Performance Results")
    lines.append("")

    lines.append(
        "RMSE recovery is calculated as original baseline RMSE "
        "minus recalibrated RMSE."
    )

    lines.append("")

    lines.append(
        "Rolling-versus-fixed improvement is calculated as "
        "fixed RMSE minus rolling RMSE. Positive values favor "
        "rolling recalibration."
    )

    lines.append("")
    lines.append(markdown_table(summary_table))
    lines.append("")

    lines.append("### Interpretation")
    lines.append("")

    lines.append(
        f"Rolling RMSE improvement decreases from "
        f"{recovery_values[0]:.6f} at zero-day delay to "
        f"{recovery_values[-1]:.6f} at seven-day delay."
    )

    lines.append("")

    lines.append(
        f"The rolling RMSE difference between seven-day and "
        f"zero-day feedback delay is **{delay_penalty:.6f}**."
    )

    lines.append("")

    lines.append(
        "Rolling recalibration improves RMSE relative to the "
        "frozen baseline at every tested delay. However, "
        "rolling MAE is worse than baseline MAE in the "
        "aggregate results."
    )

    lines.append("")
    lines.append("This indicates a metric trade-off rather than universal error improvement.")
    lines.append("")

    # --------------------------------------------------------
    # 5. DAILY CONSISTENCY
    # --------------------------------------------------------

    lines.append("## 5. Daily Consistency and Correction Behaviour")
    lines.append("")

    lines.append(
        "The following counts indicate how many evaluation days "
        "show rolling recalibration outperforming the stated comparator."
    )

    lines.append("")
    lines.append(markdown_table(daily_consistency))
    lines.append("")

    lines.append(
        "Daily counts describe consistency across the observed "
        "evaluation dates. They are not independent statistical tests."
    )

    lines.append("")

    # --------------------------------------------------------
    # 6. PAIRED BOOTSTRAP
    # --------------------------------------------------------

    lines.append("## 6. Paired Moving-Block Bootstrap")
    lines.append("")

    lines.append(
        "The paired bootstrap uses 10,000 repetitions and "
        "seven-day contiguous temporal blocks."
    )

    lines.append("")

    lines.append(
        "The same sampled date indices are used across delay "
        "settings and methods."
    )

    lines.append("")

    lines.append(
        "Confidence intervals are 95% percentile intervals. "
        "The probability-positive column is the empirical fraction "
        "of bootstrap replicates with a positive comparison."
    )

    lines.append("")
    lines.append(markdown_table(bootstrap_table))
    lines.append("")

    lines.append("### Interpretation")
    lines.append("")

    lines.append(
        "Bootstrap intervals support RMSE recovery relative "
        "to the frozen baseline for all four feedback delays."
    )

    lines.append("")

    lines.append(
        "Rolling superiority over fixed recalibration is supported "
        "at zero- and one-day delays under the seven-day-block procedure."
    )

    lines.append("")

    lines.append(
        "The rolling-versus-fixed intervals cross zero at "
        "three- and seven-day delays."
    )

    lines.append("")

    lines.append(
        "The empirical bootstrap proportion is not a posterior "
        "probability and should not be interpreted as a p-value."
    )

    lines.append("")

    # --------------------------------------------------------
    # 7. BLOCK-LENGTH SENSITIVITY
    # --------------------------------------------------------

    lines.append("## 7. Block-Length Sensitivity")
    lines.append("")

    lines.append(
        "The bootstrap analysis was repeated using 3-, 7- "
        "and 14-day contiguous blocks, with 10,000 repetitions "
        "for each block length."
    )

    lines.append("")
    lines.append(markdown_table(block_table))
    lines.append("")

    lines.append("### Interpretation")
    lines.append("")

    lines.append(
        "RMSE recovery relative to the frozen baseline remains "
        "positive across all tested delays and block lengths."
    )

    lines.append("")

    lines.append(
        "The rolling-versus-fixed advantage is consistently "
        "supported at zero- and one-day delays."
    )

    lines.append("")

    lines.append(
        "At three-day delay, the bootstrap evidence does not "
        "establish rolling superiority over fixed recalibration."
    )

    lines.append("")

    lines.append(delay_7_interpretation)
    lines.append("")

    lines.append(
        "The estimated RMSE difference between seven-day and "
        "zero-day rolling feedback remains positive across "
        "all three block lengths."
    )

    lines.append("")

    lines.append(
        "Original point estimates remain unchanged across "
        "block lengths. Only bootstrap uncertainty estimates change."
    )

    lines.append("")

    lines.append(
        "Fourteen-day blocks require particular caution because "
        "the evaluation contains only 32 days, leaving relatively "
        "few effectively independent temporal blocks."
    )

    lines.append("")
    lines.append("### Original-Period Point Estimates")
    lines.append("")
    lines.append(markdown_table(point_table))
    lines.append("")

    # --------------------------------------------------------
    # 8. MAIN FINDINGS
    # --------------------------------------------------------

    lines.append("## 8. Main Research Findings")
    lines.append("")

    findings = [
        (
            "**Recovery under delayed feedback:** Rolling "
            "recalibration reduces RMSE relative to the frozen "
            "baseline at all tested feedback delays."
        ),
        (
            "**Delay-related reduction:** Observed RMSE recovery "
            "decreases as label delay increases."
        ),
        (
            "**Short-delay rolling advantage:** Rolling "
            "recalibration outperforms fixed recalibration at "
            "zero- and one-day delays across all tested "
            "bootstrap block lengths."
        ),
        (
            "**Longer-delay uncertainty:** Evidence is "
            "insufficient to establish rolling superiority "
            "over fixed recalibration at three- and seven-day delays."
        ),
        (
            "**Metric trade-off:** RMSE recovery does not imply "
            "improvement in MAE."
        ),
    ]

    for index, finding in enumerate(findings, start=1):
        lines.append(f"{index}. {finding}")

    lines.append("")

    # --------------------------------------------------------
    # 9. LIMITATIONS
    # --------------------------------------------------------

    lines.append("## 9. Limitations")
    lines.append("")

    limitations = [
        "The evaluation covers only 32 days; conclusions may not generalize to longer operational periods.",
        "The 14-day block analysis has relatively few effective temporal blocks.",
        "The study uses one dataset and one frozen baseline model.",
        "The delayed-feedback experiment is a retrospective simulation, not a live online deployment.",
        "The tested delays and rolling-window length do not cover every possible feedback and calibration policy.",
        "RMSE and MAE respond differently to recalibration; both should be reported.",
        "Bootstrap intervals quantify uncertainty under the chosen resampling procedure, not all sources of uncertainty.",
    ]

    for item in limitations:
        lines.append(f"- {item}")

    lines.append("")

    # --------------------------------------------------------
    # 10. REPRODUCIBILITY
    # --------------------------------------------------------

    lines.append("## 10. Reproducibility and Source Reports")
    lines.append("")

    lines.append(
        "The following source reports were used to construct "
        "this consolidated research document:"
    )

    lines.append("")

    for filename in SOURCE_FILES.values():
        lines.append(f"- `reports/{filename}`")

    lines.append("")

    lines.append(
        "The original CSV files are retained independently. "
        "This document consolidates their results and does not "
        "rerun or modify the underlying experiments."
    )

    lines.append("")
    lines.append("---")
    lines.append("")

    lines.append(
        "**Research caution:** These findings are specific to "
        "the current dataset, frozen model, calibration protocol "
        "and evaluation period. They should not be generalized "
        "beyond the tested setting without further validation."
    )

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():

    print("Building delayed-feedback research report...")
    print("Project:", PROJECT_ROOT)

    if OUTPUT_PATH.exists():

        raise FileExistsError(
            "\nOutput already exists. Refusing to overwrite:\n"
            f"{OUTPUT_PATH}\n\n"
            "Rename or preserve the previous report before rerunning."
        )

    data = load_sources()

    validate_sources(data)

    report = build_report(data)

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        report,
        encoding="utf-8",
    )

    print("\nResearch report created successfully:")
    print(OUTPUT_PATH)
    print("\nReport size:", OUTPUT_PATH.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
