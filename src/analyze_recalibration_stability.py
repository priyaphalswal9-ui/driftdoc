from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

INPUT_PATH = (
    REPORT_DIR
    / "temporal_recalibration_daily_group_aware.csv"
)

OUTPUT_DAILY = (
    REPORT_DIR
    / "recalibration_stability_daily_group_aware.csv"
)

OUTPUT_SUMMARY = (
    REPORT_DIR
    / "recalibration_stability_summary_group_aware.csv"
)

ROLLING_WINDOW_DAYS = 7


# --------------------------------------------------
# 2. Load and validate group-aware daily report
# --------------------------------------------------

print("Loading group-aware temporal recalibration report...")

daily = pd.read_csv(
    INPUT_PATH,
    parse_dates=["date"],
)

daily = daily.sort_values("date").reset_index(drop=True)

required_columns = [
    "date",
    "samples",
    "original_rmse",
    "adjusted_rmse",
    "original_mean_residual",
    "adjusted_mean_residual",
]

missing_columns = [
    column
    for column in required_columns
    if column not in daily.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if daily.empty:
    raise ValueError("Input report contains no daily observations.")

if daily["date"].duplicated().any():
    raise ValueError("Duplicate dates found in daily report.")

if (daily["samples"] <= 0).any():
    raise ValueError("Invalid daily sample counts found.")

if daily[required_columns[1:]].isna().any().any():
    raise ValueError("Missing values found in required report columns.")

print(f"Evaluation days: {len(daily)}")
print(f"Evaluation samples: {daily['samples'].sum():,}")


# --------------------------------------------------
# 3. Daily recalibration improvement
# --------------------------------------------------

daily["rmse_improvement"] = (
    daily["original_rmse"] - daily["adjusted_rmse"]
)

daily["relative_rmse_improvement_percent"] = (
    daily["rmse_improvement"]
    / daily["original_rmse"]
    * 100
)


# --------------------------------------------------
# 4. Seven-day sample-weighted residual bias
# --------------------------------------------------

daily["weighted_original_residual_sum"] = (
    daily["original_mean_residual"] * daily["samples"]
)

daily["weighted_adjusted_residual_sum"] = (
    daily["adjusted_mean_residual"] * daily["samples"]
)

rolling_sample_count = (
    daily["samples"]
    .rolling(
        window=ROLLING_WINDOW_DAYS,
        min_periods=ROLLING_WINDOW_DAYS,
    )
    .sum()
)

daily["rolling_7d_original_bias"] = (
    daily["weighted_original_residual_sum"]
    .rolling(
        window=ROLLING_WINDOW_DAYS,
        min_periods=ROLLING_WINDOW_DAYS,
    )
    .sum()
    / rolling_sample_count
)

daily["rolling_7d_adjusted_bias"] = (
    daily["weighted_adjusted_residual_sum"]
    .rolling(
        window=ROLLING_WINDOW_DAYS,
        min_periods=ROLLING_WINDOW_DAYS,
    )
    .sum()
    / rolling_sample_count
)

# This is a retrospective diagnostic:
# each seven-day window includes the current day's residuals.


# --------------------------------------------------
# 5. Improvement statistics
# --------------------------------------------------

improved_days = int(
    (daily["rmse_improvement"] > 0).sum()
)

worsened_days = int(
    (daily["rmse_improvement"] < 0).sum()
)

unchanged_days = int(
    (daily["rmse_improvement"] == 0).sum()
)

total_days = len(daily)

weights = daily["samples"].to_numpy()

weighted_original_rmse = np.sqrt(
    np.average(
        daily["original_rmse"] ** 2,
        weights=weights,
    )
)

weighted_adjusted_rmse = np.sqrt(
    np.average(
        daily["adjusted_rmse"] ** 2,
        weights=weights,
    )
)

sample_weighted_original_bias = np.average(
    daily["original_mean_residual"],
    weights=weights,
)

sample_weighted_adjusted_bias = np.average(
    daily["adjusted_mean_residual"],
    weights=weights,
)

valid_rolling_bias = daily[
    "rolling_7d_adjusted_bias"
].dropna()

if valid_rolling_bias.empty:
    raise ValueError(
        "Not enough daily observations for the rolling bias analysis."
    )


# --------------------------------------------------
# 6. Build summary
# --------------------------------------------------

summary = {
    "evaluation_days": total_days,
    "evaluation_samples": int(weights.sum()),

    "improved_days": improved_days,
    "worsened_days": worsened_days,
    "unchanged_days": unchanged_days,

    "percentage_days_improved": (
        improved_days / total_days * 100
    ),

    "weighted_original_rmse": weighted_original_rmse,
    "weighted_adjusted_rmse": weighted_adjusted_rmse,

    "weighted_rmse_improvement": (
        weighted_original_rmse - weighted_adjusted_rmse
    ),

    "sample_weighted_original_bias": sample_weighted_original_bias,
    "sample_weighted_adjusted_bias": sample_weighted_adjusted_bias,

    "mean_daily_adjusted_bias": daily[
        "adjusted_mean_residual"
    ].mean(),

    "minimum_rolling_adjusted_bias": valid_rolling_bias.min(),
    "maximum_rolling_adjusted_bias": valid_rolling_bias.max(),

    "rolling_window_days": ROLLING_WINDOW_DAYS,
}


# --------------------------------------------------
# 7. Save reports
# --------------------------------------------------

daily.drop(
    columns=[
        "weighted_original_residual_sum",
        "weighted_adjusted_residual_sum",
    ]
).to_csv(
    OUTPUT_DAILY,
    index=False,
)

pd.DataFrame([summary]).to_csv(
    OUTPUT_SUMMARY,
    index=False,
)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nRECALIBRATION STABILITY ANALYSIS")
print("--------------------------------")

for key, value in summary.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:.6f}")
    else:
        print(f"{key}: {value}")

display_columns = [
    "date",
    "original_rmse",
    "adjusted_rmse",
    "rmse_improvement",
    "adjusted_mean_residual",
    "rolling_7d_adjusted_bias",
]

print("\nFirst 10 daily observations:")
print(
    daily[display_columns]
    .head(10)
    .to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\nLast 10 daily observations:")
print(
    daily[display_columns]
    .tail(10)
    .to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\nReports saved:")
print(OUTPUT_DAILY)
print(OUTPUT_SUMMARY)

print("\nRecalibration stability analysis completed.")
