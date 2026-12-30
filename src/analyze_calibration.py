
from pathlib import Path

import numpy as np
import pandas as pd


REPORT_DIR = Path("reports")
INPUT_FILE = REPORT_DIR / "daily_residual_report.csv"

print("Loading daily residual report...")

df = pd.read_csv(INPUT_FILE, parse_dates=["date"])

required_columns = [
    "date",
    "period",
    "samples",
    "mean_residual",
    "rmse",
    "target_mean",
    "avg_missingness_pct",
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

# Predicted mean = Actual mean - Mean residual
df["predicted_mean"] = (
    df["target_mean"] - df["mean_residual"]
)

# Error decomposition:
# RMSE² = Bias² + Residual Variance
df["bias_squared"] = df["mean_residual"] ** 2

df["residual_variance"] = (
    df["rmse"] ** 2 - df["bias_squared"]
).clip(lower=0)

df["bias_rmse_contribution_pct"] = (
    df["bias_squared"] / df["rmse"] ** 2
) * 100

# Save daily calibration report
daily_output = REPORT_DIR / "daily_calibration_report.csv"

df.to_csv(daily_output, index=False)


# Period-level weighted analysis
period_rows = []

for period, group in df.groupby("period"):

    weights = group["samples"].to_numpy(dtype=float)
    total_samples = weights.sum()

    def weighted_mean(column):
        return np.average(
            group[column].to_numpy(dtype=float),
            weights=weights
        )

    mean_residual = weighted_mean("mean_residual")
    actual_mean = weighted_mean("target_mean")
    predicted_mean = weighted_mean("predicted_mean")
    missingness = weighted_mean("avg_missingness_pct")

    pooled_mse = np.average(
        group["rmse"].to_numpy(dtype=float) ** 2,
        weights=weights
    )

    pooled_rmse = np.sqrt(pooled_mse)

    bias_squared = mean_residual ** 2
    residual_variance = max(
        pooled_mse - bias_squared, 0
    )

    period_rows.append({
        "period": period,
        "samples": int(total_samples),
        "actual_mean": actual_mean,
        "predicted_mean": predicted_mean,
        "mean_residual": mean_residual,
        "rmse": pooled_rmse,
        "bias_squared": bias_squared,
        "residual_variance": residual_variance,
        "bias_contribution_pct": (
            bias_squared / pooled_mse * 100
            if pooled_mse > 0 else 0
        ),
        "missingness_pct": missingness,
    })

period_summary = pd.DataFrame(period_rows)

print("\n========== CALIBRATION SUMMARY ==========")
print(period_summary.round(4).to_string(index=False))


# Daily associations: descriptive, not causal
print("\n========== DAILY ASSOCIATIONS ==========")

correlation_columns = [
    "target_mean",
    "predicted_mean",
    "mean_residual",
    "avg_missingness_pct",
    "rmse",
]

for period in ["pre", "post"]:

    subset = df[df["period"] == period]

    print(f"\n{period.upper()} PERIOD ({len(subset)} days)")

    if len(subset) < 3:
        print("Insufficient daily observations.")
        continue

    correlations = subset[correlation_columns].corr(
        method="spearman"
    )

    print(
        correlations["rmse"].round(3).to_string()
    )


# Save period summary
period_output = REPORT_DIR / "calibration_period_summary.csv"
period_summary.to_csv(period_output, index=False)

print("\nReports saved:")
print(daily_output.resolve())
print(period_output.resolve())
