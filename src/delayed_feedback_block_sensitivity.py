
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

INPUT_PATH = (
    REPORT_DIR
    / "delayed_feedback_sensitivity_daily_group_aware.csv"
)

BLOCK_LENGTHS = [3, 7, 14]
BOOTSTRAP_REPETITIONS = 10_000
RANDOM_SEED = 42

DELAYS = [0, 1, 3, 7]


# --------------------------------------------------
# 2. Load and validate daily report
# --------------------------------------------------

print("Loading delayed-feedback daily report...")

daily = pd.read_csv(
    INPUT_PATH,
    parse_dates=["date"],
)

required_columns = [
    "date",
    "label_delay_days",
    "samples",
    "original_rmse",
    "fixed_rmse",
    "rolling_rmse",
]

missing_columns = [
    col for col in required_columns
    if col not in daily.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if daily.duplicated(
    subset=["date", "label_delay_days"]
).any():
    raise ValueError(
        "Duplicate date-delay combinations found."
    )

daily = daily.sort_values(
    ["label_delay_days", "date"]
).reset_index(drop=True)

reference = (
    daily[daily["label_delay_days"] == 0]
    .sort_values("date")
    .reset_index(drop=True)
)

n_days = len(reference)

if n_days != 32:
    raise ValueError(
        f"Expected 32 evaluation days, found {n_days}."
    )

reference_dates = reference["date"].to_numpy()
samples = reference["samples"].to_numpy(dtype=float)

metrics = {}

for delay in DELAYS:

    report = (
        daily[daily["label_delay_days"] == delay]
        .sort_values("date")
        .reset_index(drop=True)
    )

    if len(report) != n_days:
        raise ValueError(
            f"Unexpected number of days for delay {delay}."
        )

    if not np.array_equal(
        report["date"].to_numpy(),
        reference_dates,
    ):
        raise ValueError(
            f"Date mismatch for delay {delay}."
        )

    if not np.array_equal(
        report["samples"].to_numpy(),
        samples,
    ):
        raise ValueError(
            f"Sample count mismatch for delay {delay}."
        )

    metrics[delay] = {
        "original": report["original_rmse"].to_numpy(),
        "fixed": report["fixed_rmse"].to_numpy(),
        "rolling": report["rolling_rmse"].to_numpy(),
    }

print(f"Evaluation days: {n_days}")
print(f"Evaluation samples: {int(samples.sum()):,}")
print(f"Block lengths: {BLOCK_LENGTHS}")
print(f"Bootstrap repetitions per block: {BOOTSTRAP_REPETITIONS}")


# --------------------------------------------------
# 3. Aggregate sample-weighted RMSE
# --------------------------------------------------

def aggregate_rmse(values, indices):

    selected_weights = samples[indices]

    return float(
        np.sqrt(
            np.average(
                values[indices] ** 2,
                weights=selected_weights,
            )
        )
    )


# --------------------------------------------------
# 4. Original-period point estimates
# --------------------------------------------------

all_indices = np.arange(n_days)

point_estimates = {}

for delay in DELAYS:

    original = aggregate_rmse(
        metrics[delay]["original"],
        all_indices,
    )

    fixed = aggregate_rmse(
        metrics[delay]["fixed"],
        all_indices,
    )

    rolling = aggregate_rmse(
        metrics[delay]["rolling"],
        all_indices,
    )

    point_estimates[delay] = {
        "recovery": original - rolling,
        "rolling_vs_fixed": fixed - rolling,
        "rolling_rmse": rolling,
    }


# --------------------------------------------------
# 5. Bootstrap summary helper
# --------------------------------------------------

def summarize(
    comparison,
    values,
    point_estimate,
    block_length,
):

    lower, upper = np.percentile(
        values,
        [2.5, 97.5],
    )

    return {
        "block_length_days": block_length,
        "comparison": comparison,
        "point_estimate": point_estimate,
        "bootstrap_mean": float(np.mean(values)),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "probability_positive": float(
            np.mean(values > 0)
        ),
    }


# --------------------------------------------------
# 6. Paired moving-block bootstrap
# --------------------------------------------------

summary_rows = []
distribution_rows = []

for block_length in BLOCK_LENGTHS:

    print(
        f"\nRunning bootstrap with "
        f"{block_length}-day blocks..."
    )

    valid_starts = np.arange(
        0,
        n_days - block_length + 1,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    bootstrap_metrics = {
        delay: {
            "recovery": [],
            "rolling_vs_fixed": [],
            "rolling_rmse": [],
        }
        for delay in DELAYS
    }

    delay_7_vs_0_values = []

    for iteration in range(BOOTSTRAP_REPETITIONS):

        sampled_indices = []

        # Sample contiguous blocks with replacement.
        # The same sampled dates are shared across all delays.

        while len(sampled_indices) < n_days:

            start = int(rng.choice(valid_starts))

            block = range(
                start,
                start + block_length,
            )

            sampled_indices.extend(block)

        sampled_indices = np.asarray(
            sampled_indices[:n_days],
            dtype=int,
        )

        bootstrap_rmse = {}

        for delay in DELAYS:

            original = aggregate_rmse(
                metrics[delay]["original"],
                sampled_indices,
            )

            fixed = aggregate_rmse(
                metrics[delay]["fixed"],
                sampled_indices,
            )

            rolling = aggregate_rmse(
                metrics[delay]["rolling"],
                sampled_indices,
            )

            bootstrap_rmse[delay] = rolling

            recovery = original - rolling
            rolling_vs_fixed = fixed - rolling

            bootstrap_metrics[delay]["recovery"].append(
                recovery
            )

            bootstrap_metrics[delay][
                "rolling_vs_fixed"
            ].append(rolling_vs_fixed)

            bootstrap_metrics[delay]["rolling_rmse"].append(
                rolling
            )

        delay_difference = (
            bootstrap_rmse[7] - bootstrap_rmse[0]
        )

        delay_7_vs_0_values.append(
            delay_difference
        )

        if (iteration + 1) % 2000 == 0:
            print(
                f"Completed {iteration + 1:,} / "
                f"{BOOTSTRAP_REPETITIONS:,}"
            )

    # Convert distributions to arrays.

    for delay in DELAYS:

        recovery_values = np.asarray(
            bootstrap_metrics[delay]["recovery"]
        )

        fixed_values = np.asarray(
            bootstrap_metrics[delay]["rolling_vs_fixed"]
        )

        rolling_values = np.asarray(
            bootstrap_metrics[delay]["rolling_rmse"]
        )

        summary_rows.append(
            summarize(
                f"delay_{delay}_recovery_improvement",
                recovery_values,
                point_estimates[delay]["recovery"],
                block_length,
            )
        )

        summary_rows.append(
            summarize(
                f"delay_{delay}_rolling_vs_fixed",
                fixed_values,
                point_estimates[delay]["rolling_vs_fixed"],
                block_length,
            )
        )

        # Store bootstrap distributions for reproducibility.

        for i in range(BOOTSTRAP_REPETITIONS):

            distribution_rows.append(
                {
                    "block_length_days": block_length,
                    "bootstrap_iteration": i + 1,
                    "label_delay_days": delay,
                    "recovery_improvement": recovery_values[i],
                    "rolling_vs_fixed_improvement": fixed_values[i],
                    "rolling_rmse": rolling_values[i],
                }
            )

    delay_values = np.asarray(
        delay_7_vs_0_values
    )

    summary_rows.append(
        summarize(
            "delay_7_vs_delay_0_rmse",
            delay_values,
            (
                point_estimates[7]["rolling_rmse"]
                - point_estimates[0]["rolling_rmse"]
            ),
            block_length,
        )
    )

    print(
        f"{block_length}-day block bootstrap completed."
    )


# --------------------------------------------------
# 7. Create output tables
# --------------------------------------------------

summary = pd.DataFrame(summary_rows)

distributions = pd.DataFrame(
    distribution_rows
)

delay_comparison = pd.DataFrame(
    [
        {
            "label_delay_days": delay,
            "original_period_recovery": (
                point_estimates[delay]["recovery"]
            ),
            "original_period_rolling_vs_fixed": (
                point_estimates[delay]["rolling_vs_fixed"]
            ),
        }
        for delay in DELAYS
    ]
)


# --------------------------------------------------
# 8. Save reports without overwriting
# --------------------------------------------------

summary_path = (
    REPORT_DIR
    / "delayed_feedback_block_sensitivity_summary.csv"
)

distribution_path = (
    REPORT_DIR
    / "delayed_feedback_block_sensitivity_distributions.csv"
)

point_path = (
    REPORT_DIR
    / "delayed_feedback_block_sensitivity_point_estimates.csv"
)

output_paths = [
    summary_path,
    distribution_path,
    point_path,
]

existing = [
    path for path in output_paths
    if path.exists()
]

if existing:
    raise FileExistsError(
        "Output files already exist. Preserve or rename them "
        "before rerunning:\n"
        + "\n".join(str(path) for path in existing)
    )

summary.to_csv(summary_path, index=False)
distributions.to_csv(distribution_path, index=False)
delay_comparison.to_csv(point_path, index=False)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nBLOCK-LENGTH SENSITIVITY RESULTS")
print("--------------------------------")

display_columns = [
    "block_length_days",
    "comparison",
    "point_estimate",
    "ci_95_lower",
    "ci_95_upper",
    "probability_positive",
]

print(
    summary[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\nOriginal-period point estimates:")
print(
    delay_comparison.round(6).to_string(index=False)
)

print("\nReports saved:")
for path in output_paths:
    print(path)

print("\nBlock-length sensitivity analysis completed.")
