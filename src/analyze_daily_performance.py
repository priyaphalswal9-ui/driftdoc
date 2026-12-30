
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from experiment_protocol import (
    EVENT_DATE,
    PROJECT_ROOT,
    load_experiment_data,
    get_experiment_indices,
    prepare_features,
)


MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 1. Load data using the shared experiment protocol
# --------------------------------------------------

x_num, x_cat, x_bin, timestamps, y = load_experiment_data()


# --------------------------------------------------
# 2. Obtain the exact group-aware experiment split
# --------------------------------------------------

train_indices, val_indices, test_indices, boundary = (
    get_experiment_indices(timestamps)
)


# --------------------------------------------------
# 3. Load the frozen group-aware baseline
# --------------------------------------------------

model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 4. Evaluate validation and post-drift test samples
# --------------------------------------------------

all_indices = np.concatenate(
    [val_indices, test_indices]
)

X = prepare_features(
    x_num,
    x_cat,
    x_bin,
    all_indices,
)

predictions = model.predict(X)


# --------------------------------------------------
# 5. Construct sample-level evaluation records
# --------------------------------------------------

results = pd.DataFrame(
    {
        "timestamp": timestamps[all_indices],
        "actual": y[all_indices],
        "prediction": predictions,
        "missingness": (
            np.isnan(x_num[all_indices]).mean(axis=1) * 100
        ),
    }
)

results["date"] = results["timestamp"].dt.date

results["squared_error"] = (
    results["actual"] - results["prediction"]
) ** 2


# --------------------------------------------------
# 6. Aggregate performance by calendar day
# --------------------------------------------------

daily = (
    results.groupby("date")
    .agg(
        samples=("actual", "size"),
        squared_error_sum=("squared_error", "sum"),
        target_mean=("actual", "mean"),
        avg_missingness=("missingness", "mean"),
    )
    .reset_index()
)

daily["daily_rmse"] = np.sqrt(
    daily["squared_error_sum"] / daily["samples"]
)


# --------------------------------------------------
# 7. Identify pre-drift and post-drift periods
# --------------------------------------------------

daily["period"] = np.where(
    daily["date"] < EVENT_DATE.date(),
    "pre-drift-validation",
    "post-drift-test",
)

daily = daily.drop(columns=["squared_error_sum"])


# --------------------------------------------------
# 8. Save a separate report for the corrected protocol
# --------------------------------------------------

output_path = (
    REPORT_DIR / "daily_performance_report_group_aware.csv"
)

daily.to_csv(output_path, index=False)


# --------------------------------------------------
# 9. Report consistency checks
# --------------------------------------------------

print("\nDAILY PERFORMANCE ANALYSIS")
print("--------------------------")

print("Model:", MODEL_PATH.name)
print("Split boundary:", boundary)

print("\nEXPECTED VS ACTUAL SAMPLE COUNTS")

print("Expected validation samples:", len(val_indices))
print(
    "Actual validation samples:",
    daily.loc[
        daily["period"] == "pre-drift-validation",
        "samples",
    ].sum(),
)

print("Expected test samples:", len(test_indices))
print(
    "Actual test samples:",
    daily.loc[
        daily["period"] == "post-drift-test",
        "samples",
    ].sum(),
)

print("\nFirst 5 days:")
print(daily.head().to_string(index=False))

print("\nLast 5 days:")
print(daily.tail().to_string(index=False))

print("\nReport saved to:", output_path)
