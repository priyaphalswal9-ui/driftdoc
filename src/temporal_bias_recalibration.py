from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from experiment_protocol import (
    EVENT_DATE,
    PROJECT_ROOT,
    load_experiment_data,
    get_experiment_indices,
    prepare_features,
)


# --------------------------------------------------
# 1. Experiment configuration
# --------------------------------------------------

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"

CALIBRATION_START = EVENT_DATE
CALIBRATION_END = pd.Timestamp("2023-11-30", tz="UTC")


# --------------------------------------------------
# 2. Load data and shared experiment split
# --------------------------------------------------

print("Loading dataset using shared experiment protocol...")

x_num, x_cat, x_bin, timestamps, y = load_experiment_data()

train_indices, val_indices, test_indices, split_boundary = (
    get_experiment_indices(timestamps)
)

print(f"Total samples: {len(y):,}")
print(f"Total features: {x_num.shape[1] + x_cat.shape[1] + x_bin.shape[1]}")
print(f"Group-aware split boundary: {split_boundary}")
print(f"Post-drift test samples: {len(test_indices):,}")


# --------------------------------------------------
# 3. Create chronological calibration/evaluation windows
# --------------------------------------------------

test_timestamps = timestamps[test_indices]

calibration_mask = (
    (test_timestamps >= CALIBRATION_START)
    & (test_timestamps < CALIBRATION_END)
)

evaluation_mask = test_timestamps >= CALIBRATION_END

cal_indices = test_indices[calibration_mask]
eval_indices = test_indices[evaluation_mask]

if len(cal_indices) == 0 or len(eval_indices) == 0:
    raise ValueError("Calibration or evaluation window is empty.")

if timestamps[cal_indices].max() >= timestamps[eval_indices].min():
    raise ValueError("Temporal leakage detected between calibration and evaluation.")

if not np.all(timestamps[cal_indices] < CALIBRATION_END):
    raise ValueError("Calibration window contains observations outside its date range.")

if not np.all(timestamps[eval_indices] >= CALIBRATION_END):
    raise ValueError("Evaluation window contains observations before its date range.")

print("\nTemporal split:")
print(
    f"Calibration: {timestamps[cal_indices].min()} "
    f"to {timestamps[cal_indices].max()}"
)
print(
    f"Evaluation:  {timestamps[eval_indices].min()} "
    f"to {timestamps[eval_indices].max()}"
)
print(f"Calibration samples: {len(cal_indices):,}")
print(f"Evaluation samples:  {len(eval_indices):,}")


# --------------------------------------------------
# 4. Prepare features and load frozen baseline model
# --------------------------------------------------

X_cal = prepare_features(x_num, x_cat, x_bin, cal_indices)
X_eval = prepare_features(x_num, x_cat, x_bin, eval_indices)

y_cal = y[cal_indices]
y_eval = y[eval_indices]

print("\nLoading group-aware frozen baseline model...")
model = joblib.load(MODEL_PATH)


# --------------------------------------------------
# 5. Generate predictions
# --------------------------------------------------

print("Generating predictions...")

pred_cal = model.predict(X_cal)
pred_eval = model.predict(X_eval)


# --------------------------------------------------
# 6. Estimate correction using calibration labels only
# --------------------------------------------------

cal_residuals = y_cal - pred_cal

correction = float(np.mean(cal_residuals))

calibration_rmse = np.sqrt(
    mean_squared_error(y_cal, pred_cal)
)

print("\nCalibration results:")
print(f"Calibration RMSE: {calibration_rmse:.6f}")
print(f"Estimated correction: {correction:.6f}")

# Residual = actual - prediction.
# Positive correction indicates underprediction.


# --------------------------------------------------
# 7. Evaluate on the later held-out period
# --------------------------------------------------

adjusted_pred = pred_eval + correction

original_residuals = y_eval - pred_eval
adjusted_residuals = y_eval - adjusted_pred

original_rmse = np.sqrt(
    mean_squared_error(y_eval, pred_eval)
)

adjusted_rmse = np.sqrt(
    mean_squared_error(y_eval, adjusted_pred)
)

original_mae = mean_absolute_error(y_eval, pred_eval)
adjusted_mae = mean_absolute_error(y_eval, adjusted_pred)

rmse_improvement = original_rmse - adjusted_rmse

relative_improvement = (
    rmse_improvement / original_rmse
) * 100

print("\nHeld-out evaluation results:")
print("-----------------------------------")
print(f"Original RMSE:        {original_rmse:.6f}")
print(f"Recalibrated RMSE:    {adjusted_rmse:.6f}")
print(f"RMSE improvement:     {rmse_improvement:.6f}")
print(f"Relative improvement: {relative_improvement:.2f}%")

print(f"\nOriginal MAE:         {original_mae:.6f}")
print(f"Recalibrated MAE:     {adjusted_mae:.6f}")

print(
    f"\nOriginal mean residual: "
    f"{np.mean(original_residuals):.6f}"
)
print(
    f"Adjusted mean residual: "
    f"{np.mean(adjusted_residuals):.6f}"
)


# --------------------------------------------------
# 8. Build daily evaluation report
# --------------------------------------------------

daily_data = pd.DataFrame(
    {
        "date": timestamps[eval_indices].date,
        "actual": y_eval,
        "original_prediction": pred_eval,
        "adjusted_prediction": adjusted_pred,
        "original_residual": original_residuals,
        "adjusted_residual": adjusted_residuals,
    }
)

daily_rows = []

for date, group in daily_data.groupby("date", sort=True):
    daily_rows.append(
        {
            "date": date,
            "samples": len(group),
            "original_rmse": np.sqrt(
                mean_squared_error(
                    group["actual"],
                    group["original_prediction"],
                )
            ),
            "adjusted_rmse": np.sqrt(
                mean_squared_error(
                    group["actual"],
                    group["adjusted_prediction"],
                )
            ),
            "original_mae": mean_absolute_error(
                group["actual"],
                group["original_prediction"],
            ),
            "adjusted_mae": mean_absolute_error(
                group["actual"],
                group["adjusted_prediction"],
            ),
            "original_mean_residual": group[
                "original_residual"
            ].mean(),
            "adjusted_mean_residual": group[
                "adjusted_residual"
            ].mean(),
        }
    )

daily_report = pd.DataFrame(daily_rows)


# --------------------------------------------------
# 9. Save group-aware reports
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

daily_path = (
    REPORT_DIR
    / "temporal_recalibration_daily_group_aware.csv"
)

summary_path = (
    REPORT_DIR
    / "temporal_recalibration_summary_group_aware.csv"
)

daily_report.to_csv(daily_path, index=False)

summary = pd.DataFrame(
    [
        {
            "calibration_start": timestamps[cal_indices].min(),
            "calibration_end": timestamps[cal_indices].max(),
            "evaluation_start": timestamps[eval_indices].min(),
            "evaluation_end": timestamps[eval_indices].max(),
            "calibration_samples": len(y_cal),
            "evaluation_samples": len(y_eval),
            "estimated_bias_correction": correction,
            "calibration_rmse": calibration_rmse,
            "original_rmse": original_rmse,
            "recalibrated_rmse": adjusted_rmse,
            "rmse_improvement": rmse_improvement,
            "relative_improvement_percent": relative_improvement,
            "original_mae": original_mae,
            "recalibrated_mae": adjusted_mae,
            "original_mean_residual": np.mean(original_residuals),
            "adjusted_mean_residual": np.mean(adjusted_residuals),
        }
    ]
)

summary.to_csv(summary_path, index=False)

print("\nDaily evaluation preview:")
print(daily_report.head(10).round(4).to_string(index=False))

print("\nReports saved:")
print(daily_path)
print(summary_path)

print("\nTemporal bias recalibration experiment completed.")
