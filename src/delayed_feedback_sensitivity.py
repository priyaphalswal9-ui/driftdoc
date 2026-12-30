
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

ROLLING_WINDOW_DAYS = 3
LABEL_DELAYS = [0, 1, 3, 7]


# --------------------------------------------------
# 2. Load data and frozen model
# --------------------------------------------------

print("Loading dataset using shared experiment protocol...")

x_num, x_cat, x_bin, timestamps, y = load_experiment_data()

train_indices, val_indices, test_indices, split_boundary = (
    get_experiment_indices(timestamps)
)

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
test_timestamps = timestamps[test_indices]

print("\nLoading frozen baseline model...")

model = joblib.load(MODEL_PATH)

print("Generating post-drift predictions...")

pred_post = model.predict(X_post)

residual_post = y_post - pred_post


# --------------------------------------------------
# 3. Construct daily data
# --------------------------------------------------

daily_data = pd.DataFrame(
    {
        "date": test_timestamps.floor("D"),
        "actual": y_post,
        "prediction": pred_post,
        "residual": residual_post,
    }
)

daily_groups = {
    date: group
    for date, group in daily_data.groupby("date", sort=True)
}


# --------------------------------------------------
# 4. Validate experiment dates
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

for current_date in evaluation_dates:

    for delay in LABEL_DELAYS:

        # Three most recent complete days whose labels
        # are available at the start of current_date.

        previous_dates = pd.date_range(
            end=current_date - pd.Timedelta(days=delay + 1),
            periods=ROLLING_WINDOW_DAYS,
            freq="D",
        )

        required_dates.update(previous_dates)

missing_dates = sorted(
    date for date in required_dates
    if date not in daily_groups
)

if missing_dates:
    raise ValueError(
        f"Missing required calendar dates: {missing_dates}"
    )

if len(calibration_dates) != 7:
    raise ValueError("Expected seven initial calibration days.")

if len(evaluation_dates) != 32:
    raise ValueError(
        f"Expected 32 evaluation days, found {len(evaluation_dates)}."
    )

print("\nExperiment periods:")

print(
    f"Initial calibration: "
    f"{calibration_dates[0].date()} to "
    f"{calibration_dates[-1].date()}"
)

print(
    f"Evaluation: "
    f"{evaluation_dates[0].date()} to "
    f"{evaluation_dates[-1].date()}"
)

print(f"Rolling window: {ROLLING_WINDOW_DAYS} days")
print(f"Label delays: {LABEL_DELAYS}")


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

print("\nInitial fixed calibration:")
print(f"Calibration samples: {len(calibration_residuals):,}")
print(f"Fixed correction: {fixed_correction:.6f}")


# --------------------------------------------------
# 6. Delayed-feedback experiment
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

    for delay in LABEL_DELAYS:

        # Latest available label date:
        # t - (delay + 1)

        available_through = (
            current_date
            - pd.Timedelta(days=delay + 1)
        )

        # Three most recent available calendar days.

        previous_dates = list(
            pd.date_range(
                end=available_through,
                periods=ROLLING_WINDOW_DAYS,
                freq="D",
            )
        )

        # Strict temporal leakage checks.

        if max(previous_dates) >= current_date:
            raise ValueError(
                f"Current/future label leakage detected: "
                f"{current_date.date()}"
            )

        if max(previous_dates) > available_through:
            raise ValueError(
                f"Unavailable labels included for "
                f"{current_date.date()}, delay={delay}"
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

        rolling_prediction = (
            prediction + rolling_correction
        )

        rolling_residual = (
            actual - rolling_prediction
        )

        rolling_rmse = np.sqrt(
            mean_squared_error(
                actual,
                rolling_prediction,
            )
        )

        rolling_mae = mean_absolute_error(
            actual,
            rolling_prediction,
        )

        results.append(
            {
                "date": current_date,
                "label_delay_days": delay,

                "samples": len(actual),

                "available_labels_through": available_through,

                "rolling_window_start": previous_dates[0],
                "rolling_window_end": previous_dates[-1],
                "rolling_window_samples": len(previous_residuals),

                "fixed_correction": fixed_correction,
                "rolling_correction": rolling_correction,

                "original_rmse": original_rmse,
                "fixed_rmse": fixed_rmse,
                "rolling_rmse": rolling_rmse,

                "original_mae": original_mae,
                "fixed_mae": fixed_mae,
                "rolling_mae": rolling_mae,

                "original_mean_residual": np.mean(
                    original_residual
                ),

                "fixed_mean_residual": np.mean(
                    fixed_residual
                ),

                "rolling_mean_residual": np.mean(
                    rolling_residual
                ),
            }
        )


# --------------------------------------------------
# 7. Create daily report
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
# 8. Aggregate metrics by label delay
# --------------------------------------------------

summary_rows = []

for delay in LABEL_DELAYS:

    report = daily_report[
        daily_report["label_delay_days"] == delay
    ].copy()

    weights = report["samples"].to_numpy()

    original_rmse = np.sqrt(
        np.average(
            report["original_rmse"] ** 2,
            weights=weights,
        )
    )

    fixed_rmse = np.sqrt(
        np.average(
            report["fixed_rmse"] ** 2,
            weights=weights,
        )
    )

    rolling_rmse = np.sqrt(
        np.average(
            report["rolling_rmse"] ** 2,
            weights=weights,
        )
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

    summary_rows.append(
        {
            "label_delay_days": delay,

            "rolling_window_days": ROLLING_WINDOW_DAYS,

            "evaluation_days": len(report),
            "evaluation_samples": int(weights.sum()),

            "fixed_correction": fixed_correction,

            "original_rmse": original_rmse,
            "fixed_rmse": fixed_rmse,
            "rolling_rmse": rolling_rmse,

            "original_mae": original_mae,
            "fixed_mae": fixed_mae,
            "rolling_mae": rolling_mae,

            "rolling_rmse_improvement": (
                original_rmse - rolling_rmse
            ),

            "rolling_vs_fixed_rmse_improvement": (
                fixed_rmse - rolling_rmse
            ),

            "rolling_mae_improvement": (
                original_mae - rolling_mae
            ),

            "rolling_improved_days": int(
                report["rolling_improved"].sum()
            ),

            "rolling_better_than_fixed_days": int(
                report["rolling_better_than_fixed"].sum()
            ),

            "mean_rolling_correction": (
                report["rolling_correction"].mean()
            ),

            "std_rolling_correction": (
                report["rolling_correction"].std()
            ),
        }
    )

summary = pd.DataFrame(summary_rows)


# --------------------------------------------------
# 9. Save independent reports
# --------------------------------------------------

REPORT_DIR.mkdir(parents=True, exist_ok=True)

daily_path = (
    REPORT_DIR
    / "delayed_feedback_sensitivity_daily_group_aware.csv"
)

summary_path = (
    REPORT_DIR
    / "delayed_feedback_sensitivity_summary_group_aware.csv"
)

if daily_path.exists() or summary_path.exists():
    raise FileExistsError(
        "Delayed-feedback report already exists. "
        "Rename or preserve the existing report before rerunning."
    )

daily_report.to_csv(daily_path, index=False)
summary.to_csv(summary_path, index=False)


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\nDELAYED-FEEDBACK SENSITIVITY RESULTS")
print("------------------------------------")

print(f"Evaluation days: {len(evaluation_dates)}")

print(
    f"Evaluation samples: "
    f"{summary['evaluation_samples'].iloc[0]:,}"
)

display_columns = [
    "label_delay_days",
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

print("\nDelay comparison:")

print(
    summary[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\nDaily correction preview:")

preview_dates = [
    evaluation_dates[0],
    evaluation_dates[1],
    evaluation_dates[-2],
    evaluation_dates[-1],
]

preview = daily_report[
    daily_report["date"].isin(preview_dates)
]

print(
    preview[
        [
            "date",
            "label_delay_days",
            "available_labels_through",
            "rolling_window_start",
            "rolling_window_end",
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

print("\nDelayed-feedback sensitivity experiment completed.")
