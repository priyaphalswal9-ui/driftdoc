
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

INPUT_PATH = REPORT_DIR / "daily_performance_report.csv"
OUTPUT_PATH = REPORT_DIR / "weekly_performance_report.csv"


# Load daily performance report
daily = pd.read_csv(INPUT_PATH)

daily["date"] = pd.to_datetime(daily["date"])

# Assign each day to its Monday-Sunday calendar week
daily["week_start"] = (
    daily["date"]
    .dt.to_period("W-SUN")
    .dt.start_time
)

# Calculate weighted values for weekly aggregation
daily["weighted_squared_error"] = (
    daily["samples"] * daily["daily_rmse"] ** 2
)

daily["weighted_target"] = (
    daily["samples"] * daily["target_mean"]
)

daily["weighted_missingness"] = (
    daily["samples"] * daily["avg_missingness"]
)


# Aggregate separately by week and evaluation period
weekly = (
    daily.groupby(["week_start", "period"])
    .agg(
        samples=("samples", "sum"),
        total_squared_error=("weighted_squared_error", "sum"),
        total_target=("weighted_target", "sum"),
        total_missingness=("weighted_missingness", "sum"),
        days_observed=("date", "nunique"),
    )
    .reset_index()
)


# Calculate weekly metrics
weekly["weekly_rmse"] = np.sqrt(
    weekly["total_squared_error"] / weekly["samples"]
)

weekly["target_mean"] = (
    weekly["total_target"] / weekly["samples"]
)

weekly["avg_missingness"] = (
    weekly["total_missingness"] / weekly["samples"]
)


# Add week end date
weekly["week_end"] = (
    weekly["week_start"] + pd.Timedelta(days=6)
)

# Keep only useful columns
weekly = weekly[
    [
        "week_start",
        "week_end",
        "period",
        "days_observed",
        "samples",
        "weekly_rmse",
        "target_mean",
        "avg_missingness",
    ]
]

weekly = weekly.sort_values("week_start").reset_index(drop=True)

# Save report
weekly.to_csv(OUTPUT_PATH, index=False)


# Display results
print("Weekly performance analysis completed!")

print("\nWeekly Performance Report:")
print(weekly.round(4).to_string(index=False))

print("\nReport saved to:", OUTPUT_PATH)
