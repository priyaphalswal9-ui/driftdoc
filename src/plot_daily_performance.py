
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_PATH = PROJECT_ROOT / "reports" / "daily_performance_report.csv"
REPORT_DIR = PROJECT_ROOT / "reports"

daily = pd.read_csv(REPORT_PATH)
daily["date"] = pd.to_datetime(daily["date"])

event_date = pd.Timestamp("2023-11-23")

fig, ax1 = plt.subplots(figsize=(14, 6))

# Daily RMSE
ax1.plot(
    daily["date"],
    daily["daily_rmse"],
    marker="o",
    markersize=3,
    label="Daily RMSE",
)

ax1.set_xlabel("Date")
ax1.set_ylabel("Daily RMSE")
ax1.set_title("Model Performance and Missingness Over Time")
ax1.axvline(
    event_date,
    linestyle="--",
    label="Nov 23: Missingness shift",
)

# Daily missingness on second axis
ax2 = ax1.twinx()

ax2.plot(
    daily["date"],
    daily["avg_missingness"],
    linestyle="-",
    alpha=0.7,
    label="Average Missingness",
)

ax2.set_ylabel("Average Missingness (%)")

# Combined legend
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()

ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

fig.autofmt_xdate()
plt.tight_layout()

output_path = REPORT_DIR / "daily_performance_plot.png"
plt.savefig(output_path, dpi=300)
plt.show()

print("Plot saved to:", output_path)
