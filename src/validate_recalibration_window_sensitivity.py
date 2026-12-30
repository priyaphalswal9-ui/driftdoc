
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

INPUT_PATH = (
    REPORT_DIR
    / "rolling_window_sensitivity_daily_group_aware.csv"
)

BLOCK_LENGTHS = [3, 7, 14]
N_ITERATIONS = 10_000
RANDOM_STATE = 42
CONFIDENCE_LEVEL = 95

DETAIL_OUTPUT = (
    REPORT_DIR
    / "recalibration_window_bootstrap_details_group_aware.csv"
)

SUMMARY_OUTPUT = (
    REPORT_DIR
    / "recalibration_window_bootstrap_summary_group_aware.csv"
)

WINDOWS = [3, 7, 14]


# ==================================================
# 2. LOAD AND VALIDATE DAILY RESULTS
# ==================================================

print("Loading rolling window sensitivity report...")

daily = pd.read_csv(INPUT_PATH)

daily["date"] = pd.to_datetime(
    daily["date"], utc=True
).dt.normalize()

required_columns = [
    "date",
    "rolling_window_days",
    "samples",
    "original_rmse",
    "fixed_rmse",
    "rolling_rmse",
    "original_mae",
    "fixed_mae",
    "rolling_mae",
]

missing_columns = [
    column for column in required_columns
    if column not in daily.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if daily[required_columns].isna().any().any():
    raise ValueError("Input report contains missing required values.")

if (daily["samples"] <= 0).any():
    raise ValueError("Non-positive sample counts found.")

if daily.duplicated(
    subset=["date", "rolling_window_days"]
).any():
    raise ValueError("Duplicate date-window combinations found.")

daily = daily.sort_values(
    ["date", "rolling_window_days"]
).reset_index(drop=True)


# ==================================================
# 3. ALIGN ALL WINDOWS ON IDENTICAL DATES
# ==================================================

date_sets = {}

for window in WINDOWS:

    subset = daily[
        daily["rolling_window_days"] == window
    ].copy()

    if len(subset) == 0:
        raise ValueError(f"No observations for window {window}.")

    date_sets[window] = set(subset["date"])

    if len(subset) != 32:
        raise ValueError(
            f"Expected 32 dates for window {window}, "
            f"found {len(subset)}."
        )

if not all(
    date_sets[window] == date_sets[WINDOWS[0]]
    for window in WINDOWS
):
    raise ValueError("Windows do not share identical evaluation dates.")

daily_wide = {}

for window in WINDOWS:

    subset = (
        daily[daily["rolling_window_days"] == window]
        .sort_values("date")
        .reset_index(drop=True)
    )

    daily_wide[window] = subset


reference = daily_wide[WINDOWS[0]]

for window in WINDOWS[1:]:

    candidate = daily_wide[window]

    if not np.array_equal(
        reference["date"].to_numpy(),
        candidate["date"].to_numpy(),
    ):
        raise ValueError("Date alignment failed.")

    if not np.array_equal(
        reference["samples"].to_numpy(),
        candidate["samples"].to_numpy(),
    ):
        raise ValueError("Sample counts differ across windows.")

    for column in [
        "original_rmse",
        "fixed_rmse",
        "original_mae",
        "fixed_mae",
    ]:
        if not np.allclose(
            reference[column].to_numpy(dtype=float),
            candidate[column].to_numpy(dtype=float),
            rtol=1e-7,
            atol=1e-9,
        ):
            raise ValueError(
                f"Common metric mismatch for {column}."
            )

dates = reference["date"].to_numpy()
samples = reference["samples"].to_numpy(dtype=float)

n_days = len(reference)

print(f"Evaluation days: {n_days}")
print(f"Evaluation samples: {int(samples.sum()):,}")
print(f"Windows: {WINDOWS}")


# ==================================================
# 4. EXTRACT DAILY METRIC ARRAYS
# ==================================================

original_rmse = reference[
    "original_rmse"
].to_numpy(dtype=float)

fixed_rmse = reference[
    "fixed_rmse"
].to_numpy(dtype=float)

original_mae = reference[
    "original_mae"
].to_numpy(dtype=float)

fixed_mae = reference[
    "fixed_mae"
].to_numpy(dtype=float)

rolling_rmse = {
    window: daily_wide[window][
        "rolling_rmse"
    ].to_numpy(dtype=float)
    for window in WINDOWS
}

rolling_mae = {
    window: daily_wide[window][
        "rolling_mae"
    ].to_numpy(dtype=float)
    for window in WINDOWS
}


# ==================================================
# 5. POOLED METRIC FUNCTIONS
# ==================================================

def pooled_rmse(values, weights):
    return np.sqrt(
        np.sum(weights * values ** 2) / np.sum(weights)
    )


def pooled_mae(values, weights):
    return np.sum(weights * values) / np.sum(weights)


# ==================================================
# 6. CALCULATE PAIRED COMPARISONS
# ==================================================

def calculate_comparisons(indices):

    weights = samples[indices]

    original_r = pooled_rmse(
        original_rmse[indices], weights
    )

    fixed_r = pooled_rmse(
        fixed_rmse[indices], weights
    )

    original_m = pooled_mae(
        original_mae[indices], weights
    )

    fixed_m = pooled_mae(
        fixed_mae[indices], weights
    )

    result = {}

    # Each rolling window against original and fixed.
    for window in WINDOWS:

        current_r = pooled_rmse(
            rolling_rmse[window][indices], weights
        )

        current_m = pooled_mae(
            rolling_mae[window][indices], weights
        )

        result[f"window_{window}d_vs_original_rmse"] = (
            original_r - current_r
        )

        result[f"window_{window}d_vs_fixed_rmse"] = (
            fixed_r - current_r
        )

        result[f"window_{window}d_vs_original_mae"] = (
            original_m - current_m
        )

        result[f"window_{window}d_vs_fixed_mae"] = (
            fixed_m - current_m
        )

    # Direct pairwise window comparisons.
    # Positive means the first window has lower error.

    pairs = [(3, 7), (3, 14), (7, 14)]

    for first, second in pairs:

        first_r = pooled_rmse(
            rolling_rmse[first][indices], weights
        )

        second_r = pooled_rmse(
            rolling_rmse[second][indices], weights
        )

        first_m = pooled_mae(
            rolling_mae[first][indices], weights
        )

        second_m = pooled_mae(
            rolling_mae[second][indices], weights
        )

        result[
            f"window_{first}d_vs_{second}d_rmse"
        ] = second_r - first_r

        result[
            f"window_{first}d_vs_{second}d_mae"
        ] = second_m - first_m

    return result


# ==================================================
# 7. OBSERVED FULL-PERIOD COMPARISONS
# ==================================================

all_indices = np.arange(n_days)

observed = calculate_comparisons(all_indices)


# ==================================================
# 8. PAIRED MOVING-BLOCK BOOTSTRAP
# ==================================================

print("\nStarting paired moving-block bootstrap...")

alpha = 1 - CONFIDENCE_LEVEL / 100

all_details = []
all_summaries = []

for block_length in BLOCK_LENGTHS:

    if block_length > n_days:
        raise ValueError(
            f"Block length {block_length} exceeds {n_days} days."
        )

    possible_starts = np.arange(
        0,
        n_days - block_length + 1,
    )

    print(
        f"\nBlock length: {block_length} days"
        f" | Possible starts: {len(possible_starts)}"
    )

    rng = np.random.default_rng(
        RANDOM_STATE + block_length
    )

    bootstrap_values = {
        metric: []
        for metric in observed
    }

    for iteration in range(1, N_ITERATIONS + 1):

        sampled_indices = []

        while len(sampled_indices) < n_days:

            start = rng.choice(possible_starts)

            block = np.arange(
                start,
                start + block_length,
            )

            sampled_indices.extend(block.tolist())

        sampled_indices = np.asarray(
            sampled_indices[:n_days],
            dtype=int,
        )

        # The SAME sampled dates are used for every window.
        result = calculate_comparisons(sampled_indices)

        for metric, value in result.items():
            bootstrap_values[metric].append(value)

    block_details = pd.DataFrame(bootstrap_values)

    block_details.insert(
        0,
        "iteration",
        np.arange(1, N_ITERATIONS + 1),
    )

    block_details.insert(
        0,
        "block_length_days",
        block_length,
    )

    all_details.append(block_details)

    for metric, observed_value in observed.items():

        values = np.asarray(
            bootstrap_values[metric],
            dtype=float,
        )

        lower, upper = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2],
        )

        all_summaries.append(
            {
                "block_length_days": block_length,
                "comparison": metric,
                "observed_improvement": observed_value,
                "ci_lower_95": lower,
                "ci_upper_95": upper,
                "bootstrap_probability_improvement_positive": (
                    np.mean(values > 0)
                ),
                "ci_excludes_zero_on_positive_side": (
                    lower > 0
                ),
                "ci_excludes_zero_on_negative_side": (
                    upper < 0
                ),
            }
        )


# ==================================================
# 9. SAVE RESULTS
# ==================================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

details_df = pd.concat(
    all_details,
    ignore_index=True,
)

summary_df = pd.DataFrame(all_summaries)

details_df.to_csv(
    DETAIL_OUTPUT,
    index=False,
)

summary_df.to_csv(
    SUMMARY_OUTPUT,
    index=False,
)


# ==================================================
# 10. DISPLAY RESULTS
# ==================================================

print("\nWINDOW SENSITIVITY BOOTSTRAP RESULTS")
print("------------------------------------")

print(f"Evaluation days: {n_days}")
print(f"Evaluation samples: {int(samples.sum()):,}")
print(f"Block lengths: {BLOCK_LENGTHS}")
print(f"Iterations per block length: {N_ITERATIONS}")

print("\nObserved pooled metrics:")

for window in WINDOWS:

    print(
        f"{window:2d}-day window | "
        f"RMSE: {pooled_rmse(rolling_rmse[window], samples):.6f} | "
        f"MAE: {pooled_mae(rolling_mae[window], samples):.6f}"
    )

print("\n95% CONFIDENCE INTERVALS")

display_columns = [
    "block_length_days",
    "comparison",
    "observed_improvement",
    "ci_lower_95",
    "ci_upper_95",
    "bootstrap_probability_improvement_positive",
]

print(
    summary_df[display_columns]
    .round(6)
    .to_string(index=False)
)

print("\nInterpretation:")
print("- Positive improvement means the first named method has lower error.")
print("- CI entirely above zero supports a positive difference.")
print("- CI containing zero indicates uncertainty.")
print("- Bootstrap probability is descriptive, not a conventional p-value.")
print("- Pairwise comparisons are exploratory and not multiplicity-adjusted.")

print("\nReports saved:")
print(DETAIL_OUTPUT.resolve())
print(SUMMARY_OUTPUT.resolve())

print("\nWindow sensitivity bootstrap completed.")
