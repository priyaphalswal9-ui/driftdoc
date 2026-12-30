
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

INPUT_PATH = REPORT_DIR / "weekly_performance_report.csv"
OUTPUT_PATH = REPORT_DIR / "weekly_performance_plot.png"


# Load weekly report
weekly = pd.read_csv(INPUT_PATH)

weekly["week_start"] = pd.to_datetime(weekly["week_start"])

# Keep pre-event validation before post-event test
weekly["period_order"] = weekly["period"].map({
    "pre-drift-validation": 0,
    "post-drift-test": 1,
})

weekly = weekly.sort_values(
    ["week_start", "period_order"]
).reset_index(drop=True)


# Create visualization
fig, ax1 = plt.subplots(figsize=(14, 6))

# Weekly RMSE
ax1.plot(
    weekly["week_start"],
    weekly["weekly_rmse"],
    marker="o",
    markersize=6,
    label="Weekly RMSE",
)

ax1.set_xlabel("Week Starting")
ax1.set_ylabel("Weekly RMSE")
ax1.set_title("Weekly Model Performance and Missingness")

# Mark event boundary
event_date = pd.Timestamp("2023-11-23")

ax1.axvline(
    event_date,
    linestyle="--",
    label="Nov 23: Missingness Shift",
)

# Missingness on secondary axis
ax2 = ax1.twinx()

ax2.plot(
    weekly["week_start"],
    weekly["avg_missingness"],
    marker="s",
    markersize=5,
    linestyle="-",
    label="Average Missingness",
)

ax2.set_ylabel("Average Missingness (%)")

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(
    lines1 + lines2,
    labels1 + labels2,
    loc="upper left",
)

fig.autofmt_xdate()
plt.tight_layout()

# Save graph
plt.savefig(OUTPUT_PATH, dpi=300)
plt.show()

print("Weekly performance visualization completed!")
print("Plot saved to:", OUTPUT_PATH)
