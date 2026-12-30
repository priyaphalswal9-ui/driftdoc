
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

BOOTSTRAP_REPETITIONS = 10_000
BLOCK_LENGTH = 7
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
    column for column in required_columns
    if column not in daily.columns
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

date_sets = {}

for delay in DELAYS:

    report = daily[
        daily["label_delay_days"] == delay
    ].copy()

    report = report.sort_values("date").reset_index(drop=True)

    if len(report) != 32:
        raise ValueError(
            f"Expected 32 days for delay {delay}, "
            f"found {len(report)}."
        )

    date_sets[delay] = tuple(report["date"])

if len(set(date_sets.values())) != 1:
    raise ValueError(
        "Evaluation dates differ across delays."
    )

reference = daily[
    daily["label_delay_days"] == 0
].sort_values("date").reset_index(drop=True)

reference_dates = reference["date"].to_numpy()
n_days = len(reference)

if BLOCK_LENGTH > n_days:
    raise ValueError("Block length exceeds evaluation period.")

for delay in DELAYS:

    report = daily[
        daily["label_delay_days"] == delay
    ].sort_values("date").reset_index(drop=True)

    if not np.array_equal(
        report["samples"].to_numpy(),
        reference["samples"].to_numpy(),
    ):
        raise ValueError(
            f"Sample counts differ for delay {delay}."
        )

print(f"Evaluation days: {n_days}")
print(f"Evaluation samples: {reference['samples'].sum():,}")
print(f"Block length: {BLOCK_LENGTH} days")
print(f"Bootstrap repetitions: {BOOTSTRAP_REPETITIONS}")


# --------------------------------------------------
# 3. Prepare paired daily metric arrays
# --------------------------------------------------

samples = reference["samples"].to_numpy(dtype=float)

metrics = {}

for delay in DELAYS:

    report = daily[
        daily["label_delay_days"] == delay
    ].sort_values("date").reset_index(drop=True)

    metrics[delay] = {
        "original_rmse": report["original_rmse"].to_numpy(),
        "fixed_rmse": report["fixed_rmse"].to_numpy(),
        "rolling_rmse": report["rolling_rmse"].to_numpy(),
    }


def aggregate_rmse(values, indices):
    """
    Reconstruct sample-weighted RMSE from daily RMSE values.
    """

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
# 4. Point estimates on original evaluation period
# --------------------------------------------------

point_estimates = {}

for delay in DELAYS:

    original = aggregate_rmse(
        metrics[delay]["original_rmse"],
        np.arange(n_days),
    )

    fixed = aggregate_rmse(
        metrics[delay]["fixed_rmse"],
        np.arange(n_days),
    )

    rolling = aggregate_rmse(
        metrics[delay]["rolling_rmse"],
        np.arange(n_days),
    )

    point_estimates[delay] = {
        "original_rmse": original,
        "fixed_rmse": fixed,
        "rolling_rmse": rolling,
        "recovery_improvement": original - rolling,
        "rolling_vs_fixed_improvement": fixed - rolling,
    }


# --------------------------------------------------
# 5. Paired moving-block bootstrap
# --------------------------------------------------

print("\nRunning paired moving-block bootstrap...")

rng = np.random.default_rng(RANDOM_SEED)

valid_starts = np.arange(
    0,
    n_days - BLOCK_LENGTH + 1,
)

bootstrap_results = []

for iteration in range(BOOTSTRAP_REPETITIONS):

    sampled_indices = []

    # Sample contiguous blocks with replacement.
    # The same sampled dates are used for every comparison.

    while len(sampled_indices) < n_days:

        start = int(
            rng.choice(valid_starts)
        )

        block = list(
            range(start, start + BLOCK_LENGTH)
        )

        sampled_indices.extend(block)

    sampled_indices = np.asarray(
        sampled_indices[:n_days],
        dtype=int,
    )

    bootstrap_row = {
        "bootstrap_iteration": iteration + 1,
    }

    bootstrap_rmse = {}

    for delay in DELAYS:

        original = aggregate_rmse(
            metrics[delay]["original_rmse"],
            sampled_indices,
        )

        fixed = aggregate_rmse(
            metrics[delay]["fixed_rmse"],
            sampled_indices,
        )

        rolling = aggregate_rmse(
            metrics[delay]["rolling_rmse"],
            sampled_indices,
        )

        bootstrap_rmse[delay] = {
            "original": original,
            "fixed": fixed,
            "rolling": rolling,
        }

        bootstrap_row[
            f"delay_{delay}_recovery_improvement"
        ] = original - rolling

        bootstrap_row[
            f"delay_{delay}_rolling_vs_fixed"
        ] = fixed - rolling

    # Positive value means delayed feedback
    # has higher RMSE than zero-delay feedback.

    bootstrap_row[
        "delay_7_vs_delay_0_rmse"
    ] = (
        bootstrap_rmse[7]["rolling"]
        - bootstrap_rmse[0]["rolling"]
    )

    bootstrap_results.append(bootstrap_row)

    if (iteration + 1) % 2000 == 0:
        print(
            f"Completed {iteration + 1:,} / "
            f"{BOOTSTRAP_REPETITIONS:,}"
        )


bootstrap_df = pd.DataFrame(bootstrap_results)


# --------------------------------------------------
# 6. Calculate confidence intervals
# --------------------------------------------------

def summarize_distribution(
    name,
    values,
    point_estimate,
):
    values = np.asarray(values)

    lower, upper = np.percentile(
        values,
        [2.5, 97.5],
    )

    return {
        "comparison": name,
        "point_estimate": point_estimate,
        "bootstrap_mean": float(np.mean(values)),
        "ci_95_lower": float(lower),
        "ci_95_upper": float(upper),
        "probability_positive": float(
            np.mean(values > 0)
        ),
    }


summary_rows = []

# Recovery over original baseline and rolling vs fixed.

for delay in DELAYS:

    point = point_estimates[delay]

    recovery_values = bootstrap_df[
        f"delay_{delay}_recovery_improvement"
    ].to_numpy()

    summary_rows.append(
        summarize_distribution(
            f"delay_{delay}_recovery_improvement",
            recovery_values,
            point["recovery_improvement"],
        )
    )

    fixed_values = bootstrap_df[
        f"delay_{delay}_rolling_vs_fixed"
    ].to_numpy()

    summary_rows.append(
        summarize_distribution(
            f"delay_{delay}_rolling_vs_fixed",
            fixed_values,
            point["rolling_vs_fixed_improvement"],
        )
    )


# Delay 7 vs delay 0 comparison.

delay_difference_values = bootstrap_df[
    "delay_7_vs_delay_0_rmse"
].to_numpy()

delay_difference_point = (
    point_estimates[7]["rolling_rmse"]
    - point_estimates[0]["rolling_rmse"]
)

summary_rows.append(
    summarize_distribution(
        "delay_7_vs_delay_0_rmse",
        delay_difference_values,
        delay_difference_point,
    )
)

summary = pd.DataFrame(summary_rows)


# --------------------------------------------------
# 7. Save independent outputs
# --------------------------------------------------

summary_path = (
    REPORT_DIR
    / "delayed_feedback_bootstrap_summary.csv"
)

distribution_path = (
    REPORT_DIR
    / "delayed_feedback_bootstrap_distributions.csv"
)

if summary_path.exists() or distribution_path.exists():
    raise FileExistsError(
        "Bootstrap output already exists. "
        "Preserve or rename existing files before rerunning."
    )

summary.to_csv(summary_path, index=False)
bootstrap_df.to_csv(distribution_path, index=False)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("\nDELAYED-FEEDBACK BOOTSTRAP RESULTS")
print("----------------------------------")

print(
    summary.round(6).to_string(index=False)
)

print("\nOriginal-period point estimates:")

point_table = pd.DataFrame.from_dict(
    point_estimates,
    orient="index",
)

point_table.index.name = "label_delay_days"

print(
    point_table.round(6).to_string()
)

print("\nReports saved:")
print(summary_path)
print(distribution_path)

print("\nDelayed-feedback bootstrap completed.")
