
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


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA THROUGH SHARED PROTOCOL
# --------------------------------------------------

print("Loading dataset...")

x_num, x_cat, x_bin, timestamps, y = load_experiment_data()

print("Numeric features:", x_num.shape[1])


# --------------------------------------------------
# 3. USE THE EXACT GROUP-AWARE SPLIT
# --------------------------------------------------

train_indices, val_indices, test_indices, boundary = (
    get_experiment_indices(timestamps)
)

print("\nEXPERIMENT SPLIT")
print("----------------")
print("Boundary:", boundary)
print("Validation samples:", len(val_indices))
print("Test samples:", len(test_indices))


# --------------------------------------------------
# 4. LOAD FROZEN GROUP-AWARE MODEL
# --------------------------------------------------

print("\nLoading group-aware baseline model...")

model = joblib.load(MODEL_PATH)

eval_indices = np.concatenate(
    [val_indices, test_indices]
)

X_eval = prepare_features(
    x_num,
    x_cat,
    x_bin,
    eval_indices,
)

y_true = y[eval_indices]
y_pred = model.predict(X_eval)

residuals = y_true - y_pred

print("Predictions completed.")
print("Evaluation matrix:", X_eval.shape)


# --------------------------------------------------
# 5. SAMPLE-LEVEL DIAGNOSTICS
# --------------------------------------------------

missingness_pct = (
    np.isnan(x_num[eval_indices]).mean(axis=1) * 100
)

evaluation_timestamps = timestamps[eval_indices]

results = pd.DataFrame({
    "timestamp": evaluation_timestamps,
    "date": evaluation_timestamps.date,
    "period": np.where(
        evaluation_timestamps < EVENT_DATE,
        "pre",
        "post",
    ),
    "actual": y_true,
    "predicted": y_pred,
    "residual": residuals,
    "absolute_error": np.abs(residuals),
    "squared_error": residuals ** 2,
    "missingness_pct": missingness_pct,
})


# --------------------------------------------------
# 6. PERIOD-LEVEL RESIDUAL SUMMARY
# --------------------------------------------------

period_summary = (
    results.groupby("period")
    .agg(
        samples=("residual", "size"),
        mean_residual=("residual", "mean"),
        median_residual=("residual", "median"),
        residual_std=("residual", "std"),
        mean_absolute_error=("absolute_error", "mean"),
        mean_squared_error=("squared_error", "mean"),
        target_mean=("actual", "mean"),
        target_std=("actual", "std"),
        avg_missingness_pct=("missingness_pct", "mean"),
    )
    .reset_index()
)

period_summary["rmse"] = np.sqrt(
    period_summary["mean_squared_error"]
)

period_summary = period_summary.drop(
    columns=["mean_squared_error"]
)


# --------------------------------------------------
# 7. DAILY RESIDUAL SUMMARY
# --------------------------------------------------

daily_summary = (
    results.groupby(["date", "period"])
    .agg(
        samples=("residual", "size"),
        mean_residual=("residual", "mean"),
        median_residual=("residual", "median"),
        residual_std=("residual", "std"),
        mae=("absolute_error", "mean"),
        mean_squared_error=("squared_error", "mean"),
        target_mean=("actual", "mean"),
        target_std=("actual", "std"),
        avg_missingness_pct=("missingness_pct", "mean"),
    )
    .reset_index()
)

daily_summary["rmse"] = np.sqrt(
    daily_summary["mean_squared_error"]
)

daily_summary = daily_summary.drop(
    columns=["mean_squared_error"]
)


# --------------------------------------------------
# 8. SAVE REPORTS WITHOUT OVERWRITING OLD RESULTS
# --------------------------------------------------

period_path = (
    REPORT_DIR / "residual_period_summary_group_aware.csv"
)

daily_path = (
    REPORT_DIR / "daily_residual_report_group_aware.csv"
)

period_summary.to_csv(period_path, index=False)
daily_summary.to_csv(daily_path, index=False)


# --------------------------------------------------
# 9. VALIDATION CHECKS
# --------------------------------------------------

print("\nSAMPLE COUNT VALIDATION")
print("-----------------------")

print(
    "Pre-drift:",
    (results["period"] == "pre").sum(),
    "| Expected:",
    len(val_indices),
)

print(
    "Post-drift:",
    (results["period"] == "post").sum(),
    "| Expected:",
    len(test_indices),
)


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== PERIOD RESIDUAL SUMMARY ==========\n")
print(period_summary.round(4).to_string(index=False))

print("\n========== FIRST DAILY RECORDS ==========\n")
print(daily_summary.head(10).round(4).to_string(index=False))

print("\n========== LAST DAILY RECORDS ==========\n")
print(daily_summary.tail(10).round(4).to_string(index=False))

print("\nReports saved:")
print(period_path)
print(daily_path)
