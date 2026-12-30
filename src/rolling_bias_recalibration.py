from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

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
EVALUATION_START = pd.Timestamp("2023-11-30", tz="UTC")

ROLLING_WINDOW_DAYS = 7


# --------------------------------------------------
# 2. Load dataset using shared protocol
# --------------------------------------------------

print("Loading dataset using shared experiment protocol...")

x_num, x_cat, x_bin, timestamps, y = load_experiment_data()

train_indices, val_indices, test_indices, split_boundary = (
    get_experiment_indices(timestamps)
)

test_timestamps = timestamps[test_indices]

print(f"Total samples: {len(y):,}")
print(f"Group-aware split boundary: {split_boundary}")
print(f"Post-drift test samples: {len(test_indices):,}")


# --------------------------------------------------
# 3. Prepare post-drift data and predictions
# --------------------------------------------------

X_post = prepare_features(
    x_num,
    x_cat,
    x_bin,
    test_indices,
)

y_post = y[test_indices]

print("\nLoading group-aware frozen baseline model...")
model = joblib.load(MODEL_PATH)

print("Generating post-drift predictions...")
pred_post = model.predict(X_post)

residual_post = y_post - pred_post

post_dates = test_timestamps.floor("D")

daily_data = pd.DataFrame(
    {
        "date": post_dates,
        "actual": y_post,
        "prediction": pred_post,
        "residual": residual_post,
    }
)

daily_groups = {
    date: group
    for date, group in daily_data.groupby("date", sort=True)
}

all_dates = sorted(daily_groups.keys())


# --------------------------------------------------
# 4. Validate calibration and evaluation windows
# --------------------------------------------------

expected_calibration_dates = pd.date_range(
    start=CALIBRATION_START,
    end=EVALUATION_START - pd.Timedelta(days=1),
    freq="D",
)

calibration_dates = [
    date
    for date in all_dates
    if CALIBRATION_START <= date < EVALUATION_START
]

evaluation_dates = [
    date
    for date in all_dates
    if date >= EVALUATION_START
]

if len(calibration_dates) != ROLLING_WINDOW_DAYS:
    raise ValueError(
        f"Expected {ROLLING_WINDOW_DAYS} calibration dates, "
        f"found {len(calibration_dates)}."
    )

if calibration_dates != list(expected_calibration_dates):
    raise ValueError(
        "Calibration dates do not match the expected consecutive "
        "seven-day calendar window."
    )

if not evaluation_dates:
    raise ValueError("Evaluation period is empty.")

if min(evaluation_dates) < EVALUATION_START:
    raise ValueError("Evaluation contains dates before evaluation start.")

print("\nTemporal windows:")
print(
    f"Calibration: {calibration_dates[0]} "
    f"to {calibration_dates[-1]}"
)
print(
    f"Evaluation:  {evaluation_dates[0]} "
    f"to {evaluation_dates[-1]}"
)


# --------------------------------------------------
# 5. Estimate fixed calibration correction
# --------------------------------------------------

calibration_residuals = np.concatenate(
    [
        daily_groups[date]["residual"].to_numpy()
        for date in calibration_dates
    ]
)

fixed_correction = float(
    np.mean(calibration_residuals)
)

calibration_samples = len(calibration_residuals)

print("\nInitial fixed correction:")
print(f"Calibration samples: {calibration_samples:,}")
print(f"Fixed correction: {fixed_correction:.6f}")


# --------------------------------------------------
# 6. Rolling recalibration with delayed feedback
# --------------------------------------------------

results = []

for current_date in evaluation_dates:

    # The correction uses only the seven complete
    # calendar days immediately preceding current_date.

    previous_dates = [
        current_date - pd.Timedelta(days=i)
        for i in range(ROLLING_WINDOW_DAYS, 0, -1)
    ]

    missing_dates = [
        date
        for date in previous_dates
        if date not in daily_groups
    ]

    if missing_dates:
        raise ValueError(
            f"Missing prior days for {current_date.date()}: "
            f"{missing_dates}"
        )

    # Explicit chronological leakage check.
    if not all(date < current_date for date in previous_dates):
        raise ValueError(
            f"Temporal leakage detected for {current_date.date()}."
        )

    previous_residuals = np.concatenate(
        [
            daily_groups[date]["residual"].to_numpy()
            for date in previous_dates
        ]
    )

    rolling_correction = float(
        np.mean(previous_residuals)
    )

    # Current day's labels are used only for evaluation.
    current = daily_groups[current_date]

    actual = current["actual"].to_numpy()
    prediction = current["prediction"].to_numpy()

    original_prediction = prediction
    fixed_prediction = prediction + fixed_correction
    rolling_prediction = prediction + rolling_correction

    original_residual = actual - original_prediction
    fixed_residual = actual - fixed_prediction
    rolling_residual = actual - rolling_prediction

    results.append(
        {
            "date": current_date,
            "samples": len(actual),

            "rolling_window_start": previous_dates[0],
            "rolling_window_end": previous_dates[-1],
            "rolling_window_samples": len(previous_residuals),

            "fixed_correction": fixed_correction,
            "rolling_correction": rolling_correction,

            "original_rmse": np.sqrt(
                mean_squared_error(actual, original_prediction)
            ),
            "fixed_rmse": np.sqrt(
                mean_squared_error(actual, fixed_prediction)
            ),
            "rolling_rmse": np.sqrt(
                mean_squared_error(actual, rolling_prediction)
            ),

            "original_mae": mean_absolute_error(
                actual, original_prediction
            ),
            "fixed_mae": mean_absolute_error(
                actual, fixed_prediction
            ),
            "rolling_mae": mean_absolute_error(
                actual, rolling_prediction
            ),

            "original_mean_residual": np.mean(original_residual),
            "fixed_mean_residual": np.mean(fixed_residual),
            "rolling_mean_residual": np.mean(rolling_residual),
        }
    )


# --------------------------------------------------
# 7. Aggregate evaluation results
# --------------------------------------------------

report = pd.DataFrame(results)

weights = report["samples"].to_numpy()

# Reconstruct sample-weighted overall RMSE from
# daily mean squared errors.
original_rmse = np.sqrt(
    np.average(report["original_rmse"] ** 2, weights=weights)
)

fixed_rmse = np.sqrt(
    np.average(report["fixed_rmse"] ** 2, weights=weights)
)

rolling_rmse = np.sqrt(
    np.average(report["rolling_rmse"] ** 2, weights=weights)
)

original_mae = np.average(
    report["original_mae"],
    weights=weights,
)

fixed_mae = np.average(
    report["fixed_mae"],
    weights=weights,
)

rolling_mae = np.average(
    report["rolling_mae"],
    weights=weights,
)

summary = pd.DataFrame(
    [
        {
            "calibration_start": calibration_dates[0],
            "calibration_end": calibration_dates[-1],
            "evaluation_start": evaluation_dates[0],
            "evaluation_end": evaluation_dates[-1],

            "calibration_days": len(calibration_dates),
            "calibration_samples": calibration_samples,
            "rolling_window_days": ROLLING_WINDOW_DAYS,

            "evaluation_days": len(report),
            "evaluation_samples": int(weights.sum()),

            "fixed_calibration_correction": fixed_correction,

            "original_rmse": original_rmse,
            "fixed_rmse": fixed_rmse,
            "rolling_rmse": rolling_rmse,

            "original_mae": original_mae,
            "fixed_mae": fixed_mae,
            "rolling_mae": rolling_mae,

            "fixed_rmse_improvement": original_rmse - fixed_rmse,
            "rolling_rmse_improvement": original_rmse - rolling_rmse,

            "rolling_vs_fixed_rmse_improvement": (
                fixed_rmse - rolling_rmse
            ),

            "fixed_mae_improvement": original_mae - fixed_mae,
            "rolling_mae_improvement": original_mae - rolling_mae,
        }
    ]
)


# --------------------------------------------------
# 8. Daily comparison indicators
# --------------------------------------------------

report["fixed_improved"] = (
    report["fixed_rmse"] < report["original_rmse"]
)

report["rolling_improved"] = (
    report["rolling_rmse"] < report["original_rmse"]
)

report["rolling_better_than_fixed"] = (
    report["rolling_rmse"] < report["fixed_rmse"]
)


# --------------------------------------------------
# 9. Save group-aware reports
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

daily_path = (
    REPORT_DIR
    / "rolling_recalibration_daily_group_aware.csv"
)

summary_path = (
    REPORT_DIR
    / "rolling_recalibration_summary_group_aware.csv"
)

report.to_csv(daily_path, index=False)
summary.to_csv(summary_path, index=False)


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\nROLLING RECALIBRATION EXPERIMENT")
print("--------------------------------")

print(f"Calibration days: {len(calibration_dates)}")
print(f"Calibration samples: {calibration_samples:,}")
print(f"Evaluation days: {len(report)}")
print(f"Evaluation samples: {weights.sum():,}")

print("\nOverall RMSE comparison:")
print(f"Original RMSE:  {original_rmse:.6f}")
print(f"Fixed RMSE:     {fixed_rmse:.6f}")
print(f"Rolling RMSE:   {rolling_rmse:.6f}")

print("\nRMSE improvement:")
print(f"Fixed vs original:   {original_rmse - fixed_rmse:.6f}")
print(f"Rolling vs original: {original_rmse - rolling_rmse:.6f}")
print(f"Rolling vs fixed:    {fixed_rmse - rolling_rmse:.6f}")

print("\nMAE comparison:")
print(f"Original MAE: {original_mae:.6f}")
print(f"Fixed MAE:    {fixed_mae:.6f}")
print(f"Rolling MAE:  {rolling_mae:.6f}")

print("\nDaily improvement:")
print(
    f"Fixed improved days: "
    f"{report['fixed_improved'].sum()} / {len(report)}"
)

print(
    f"Rolling improved days: "
    f"{report['rolling_improved'].sum()} / {len(report)}"
)

print(
    f"Rolling better than fixed: "
    f"{report['rolling_better_than_fixed'].sum()} / {len(report)}"
)

print("\nFirst 5 evaluation days:")
print(
    report[
        [
            "date",
            "fixed_correction",
            "rolling_correction",
            "original_rmse",
            "fixed_rmse",
            "rolling_rmse",
        ]
    ].head().round(4).to_string(index=False)
)

print("\nLast 5 evaluation days:")
print(
    report[
        [
            "date",
            "fixed_correction",
            "rolling_correction",
            "original_rmse",
            "fixed_rmse",
            "rolling_rmse",
        ]
    ].tail().round(4).to_string(index=False)
)

print("\nReports saved:")
print(daily_path)
print(summary_path)

print("\nRolling recalibration experiment completed.")
