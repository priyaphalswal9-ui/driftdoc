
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
CALIBRATION_END = pd.Timestamp("2023-11-30", tz="UTC")

EVALUATION_START = pd.Timestamp("2023-12-07", tz="UTC")
EVALUATION_END = pd.Timestamp("2024-01-08", tz="UTC")

WINDOWS = [3, 7, 14]


# --------------------------------------------------
# 2. Load data and frozen baseline model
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

X_post = prepare_features(
    x_num,
    x_cat,
    x_bin,
    test_indices,
)

y_post = y[test_indices]

print("\nLoading frozen baseline model...")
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
# 3. Validate common calibration and evaluation dates
# --------------------------------------------------

calibration_dates = list(
    pd.date_range(
        start=CALIBRATION_START,
        end=CALIBRATION_END - pd.Timedelta(days=1),
        freq="D",
    )
)

evaluation_dates = list(
    pd.date_range(
        start=EVALUATION_START,
        end=EVALUATION_END - pd.Timedelta(days=1),
        freq="D",
    )
)

required_dates = set(calibration_dates + evaluation_dates)

for window in WINDOWS:
    first_window_dates = pd.date_range(
        end=EVALUATION_START - pd.Timedelta(days=1),
        periods=window,
        freq="D",
    )
    required_dates.update(first_window_dates)

missing_dates = sorted(
    date for date in required_dates
    if date not in daily_groups
)

if missing_dates:
    raise ValueError(
        f"Missing required calendar dates: {missing_dates}"
    )

if len(calibration_dates) != 7:
    raise ValueError("Expected exactly seven initial calibration days.")

if len(evaluation_dates) != 32:
    raise ValueError(
        f"Expected 32 common evaluation days, "
        f"found {len(evaluation_dates)}."
    )

print("\nExperiment periods:")
print(
    f"Initial calibration: {calibration_dates[0].date()} "
    f"to {calibration_dates[-1].date()}"
)
print(
    f"Common evaluation: {evaluation_dates[0].date()} "
    f"to {evaluation_dates[-1].date()}"
)
print(f"Rolling windows: {WINDOWS}")


# --------------------------------------------------
# 4. Estimate fixed correction
# --------------------------------------------------

calibration_residuals = np.concatenate(
    [
        daily_groups[date]["residual"].to_numpy()
        for date in calibration_dates
    ]
)

fixed_correction = float(np.mean(calibration_residuals))

calibration_samples = len(calibration_residuals)

print("\nInitial fixed calibration:")
print(f"Calibration samples: {calibration_samples:,}")
print(f"Fixed correction: {fixed_correction:.6f}")


# --------------------------------------------------
# 5. Rolling window sensitivity experiment
# --------------------------------------------------

results = []

for current_date in evaluation_dates:

    current = daily_groups[current_date]

    actual = current["actual"].to_numpy()
    prediction = current["prediction"].to_numpy()

    original_residual = actual - prediction

    fixed_prediction = prediction + fixed_correction
    fixed_residual = actual - fixed_prediction

    original_rmse = np.sqrt(
        mean_squared_error(actual, prediction)
    )
    fixed_rmse = np.sqrt(
        mean_squared_error(actual, fixed_prediction)
    )

    original_mae = mean_absolute_error(actual, prediction)
    fixed_mae = mean_absolute_error(actual, fixed_prediction)

    for window in WINDOWS:

        # Use exactly the preceding W calendar days.
        # Current-day and future labels are excluded.

        previous_dates = list(
            pd.date_range(
                end=current_date - pd.Timedelta(days=1),
                periods=window,
                freq="D",
            )
        )

        if not all(date < current_date for date in previous_dates):
            raise ValueError(
                f"Temporal leakage detected for {current_date.date()}."
            )

        missing_prior_dates = [
            date for date in previous_dates
            if date not in daily_groups
        ]

        if missing_prior_dates:
            raise ValueError(
                f"Missing prior dates for {current_date.date()}: "
                f"{missing_prior_dates}"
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

        rolling_prediction = prediction + rolling_correction
        rolling_residual = actual - rolling_prediction

        results.append(
            {
                "date": current_date,
                "rolling_window_days": window,
                "samples": len(actual),

                "rolling_window_start": previous_dates[0],
                "rolling_window_end": previous_dates[-1],
                "rolling_window_samples": len(previous_residuals),

                "fixed_correction": fixed_correction,
                "rolling_correction": rolling_correction,

                "original_rmse": original_rmse,
                "fixed_rmse": fixed_rmse,
                "rolling_rmse": np.sqrt(
                    mean_squared_error(actual, rolling_prediction)
                ),

                "original_mae": original_mae,
                "fixed_mae": fixed_mae,
                "rolling_mae": mean_absolute_error(
                    actual, rolling_prediction
                ),

                "original_mean_residual": np.mean(original_residual),
                "fixed_mean_residual": np.mean(fixed_residual),
                "rolling_mean_residual": np.mean(rolling_residual),
            }
        )


# --------------------------------------------------
# 6. Create daily report
# --------------------------------------------------

daily_report = pd.DataFrame(results)

daily_report["rolling_improved"] = (
    daily_report["rolling_rmse"]
    < daily_report["original_rmse"]
)

daily_report["rolling_better_than_fixed"] = (
    daily_report["rolling_rmse"]
    < daily_report["fixed_rmse"]
)


# --------------------------------------------------
# 7. Aggregate metrics for each window
# --------------------------------------------------

summary_rows = []

for window in WINDOWS:

    report = daily_report[
        daily_report["rolling_window_days"] == window
    ].copy()

    weights = report["samples"].to_numpy()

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
        report["original_mae"], weights=weights
    )

    fixed_mae = np.average(
        report["fixed_mae"], weights=weights
    )

    rolling_mae = np.average(
        report["rolling_mae"], weights=weights
    )

    summary_rows.append(
        {
            "rolling_window_days": window,

            "calibration_start": calibration_dates[0],
            "calibration_end": calibration_dates[-1],
            "evaluation_start": evaluation_dates[0],
            "evaluation_end": evaluation_dates[-1],

            "initial_calibration_days": len(calibration_dates),
            "initial_calibration_samples": calibration_samples,

            "evaluation_days": len(report),
            "evaluation_samples": int(weights.sum()),

            "fixed_correction": fixed_correction,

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

            "rolling_improved_days": int(
                report["rolling_improved"].sum()
            ),

            "rolling_better_than_fixed_days": int(
                report["rolling_better_than_fixed"].sum()
            ),

            "mean_rolling_correction": report[
                "rolling_correction"
            ].mean(),

            "std_rolling_correction": report[
                "rolling_correction"
            ].std(),
        }
    )

summary = pd.DataFrame(summary_rows)


# --------------------------------------------------
# 8. Save reports without overwriting earlier results
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

daily_path = (
    REPORT_DIR
    / "rolling_window_sensitivity_daily_group_aware.csv"
)

summary_path = (
    REPORT_DIR
    / "rolling_window_sensitivity_summary_group_aware.csv"
)

daily_report.to_csv(daily_path, index=False)
summary.to_csv(summary_path, index=False)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nROLLING WINDOW SENSITIVITY RESULTS")
print("----------------------------------")

print(f"Evaluation days: {len(evaluation_dates)}")
print(f"Evaluation samples: {summary['evaluation_samples'].iloc[0]:,}")

print("\nWindow comparison:")

display_columns = [
    "rolling_window_days",
    "original_rmse",
    "fixed_rmse",
    "rolling_rmse",
    "rolling_rmse_improvement",
    "rolling_vs_fixed_rmse_improvement",
    "original_mae",
    "rolling_mae",
    "rolling_improved_days",
    "rolling_better_than_fixed_days",
]

print(
    summary[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\nDaily correction preview:")

preview = daily_report[
    daily_report["date"].isin(
        [
            evaluation_dates[0],
            evaluation_dates[1],
            evaluation_dates[-2],
            evaluation_dates[-1],
        ]
    )
]

print(
    preview[
        [
            "date",
            "rolling_window_days",
            "rolling_correction",
            "rolling_rmse",
            "rolling_mae",
        ]
    ]
    .round(5)
    .to_string(index=False)
)

print("\nReports saved:")
print(daily_path)
print(summary_path)

print("\nRolling window sensitivity experiment completed.")
