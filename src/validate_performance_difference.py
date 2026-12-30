
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "reports"

FIXED_INPUT = (
    REPORT_DIR / "temporal_recalibration_daily_group_aware.csv"
)

ROLLING_INPUT = (
    REPORT_DIR / "rolling_recalibration_daily_group_aware.csv"
)

BLOCK_LENGTHS = [3, 7, 14]
N_ITERATIONS = 10_000
RANDOM_STATE = 42
CONFIDENCE_LEVEL = 95

DETAIL_OUTPUT = (
    REPORT_DIR
    / "recalibration_block_bootstrap_sensitivity_details_group_aware.csv"
)

SUMMARY_OUTPUT = (
    REPORT_DIR
    / "recalibration_block_bootstrap_sensitivity_summary_group_aware.csv"
)


# ==================================================
# LOAD AND VALIDATE INPUT REPORTS
# ==================================================

print("Loading group-aware recalibration reports...")

fixed = pd.read_csv(FIXED_INPUT)
rolling = pd.read_csv(ROLLING_INPUT)

fixed["date"] = pd.to_datetime(
    fixed["date"], utc=True
).dt.normalize()

rolling["date"] = pd.to_datetime(
    rolling["date"], utc=True
).dt.normalize()

fixed_required = [
    "date",
    "samples",
    "original_rmse",
    "adjusted_rmse",
    "original_mae",
    "adjusted_mae",
]

rolling_required = [
    "date",
    "samples",
    "original_rmse",
    "fixed_rmse",
    "rolling_rmse",
    "original_mae",
    "fixed_mae",
    "rolling_mae",
]

for name, frame, required in [
    ("Fixed report", fixed, fixed_required),
    ("Rolling report", rolling, rolling_required),
]:
    missing = [
        col for col in required if col not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{name} missing columns: {missing}"
        )

    if frame["date"].duplicated().any():
        raise ValueError(
            f"{name} contains duplicate dates."
        )

    if frame[required].isna().any().any():
        raise ValueError(
            f"{name} contains missing required values."
        )

    if (frame["samples"] <= 0).any():
        raise ValueError(
            f"{name} contains non-positive sample counts."
        )


# ==================================================
# ALIGN REPORTS BY DATE AND SAMPLE COUNT
# ==================================================

daily = fixed.merge(
    rolling,
    on=["date", "samples"],
    how="inner",
    suffixes=("_fixed_report", "_rolling_report"),
    validate="one_to_one",
)

if len(daily) != len(fixed) or len(daily) != len(rolling):
    raise ValueError(
        "The two reports do not have matching dates "
        "and sample counts."
    )

daily = daily.sort_values("date").reset_index(drop=True)

date_differences = daily["date"].diff().dropna()

if not (
    date_differences == pd.Timedelta(days=1)
).all():
    raise ValueError(
        "Evaluation dates are not consecutive."
    )


# ==================================================
# CHECK METRIC CONSISTENCY
# ==================================================

consistency_checks = [
    (
        "original_rmse_fixed_report",
        "original_rmse_rolling_report",
    ),
    (
        "original_mae_fixed_report",
        "original_mae_rolling_report",
    ),
    ("adjusted_rmse", "fixed_rmse"),
    ("adjusted_mae", "fixed_mae"),
]

for left, right in consistency_checks:
    if not np.allclose(
        daily[left].to_numpy(dtype=float),
        daily[right].to_numpy(dtype=float),
        rtol=1e-7,
        atol=1e-9,
    ):
        raise ValueError(
            f"Metric mismatch: {left} vs {right}"
        )


# ==================================================
# EXTRACT DAILY ARRAYS
# ==================================================

samples = daily["samples"].to_numpy(dtype=float)

original_rmse = daily[
    "original_rmse_fixed_report"
].to_numpy(dtype=float)

fixed_rmse = daily[
    "fixed_rmse"
].to_numpy(dtype=float)

rolling_rmse = daily[
    "rolling_rmse"
].to_numpy(dtype=float)

original_mae = daily[
    "original_mae_fixed_report"
].to_numpy(dtype=float)

fixed_mae = daily[
    "fixed_mae"
].to_numpy(dtype=float)

rolling_mae = daily[
    "rolling_mae"
].to_numpy(dtype=float)

n_days = len(daily)


# ==================================================
# POOLED METRICS
# ==================================================

def pooled_rmse(values, weights):
    return np.sqrt(
        np.sum(weights * values ** 2) / np.sum(weights)
    )


def pooled_mae(values, weights):
    return np.sum(weights * values) / np.sum(weights)


def calculate_comparisons(indices):
    """
    Positive improvement means the second method
    has lower error than the first method.
    """

    weights = samples[indices]

    original_r = pooled_rmse(
        original_rmse[indices], weights
    )

    fixed_r = pooled_rmse(
        fixed_rmse[indices], weights
    )

    rolling_r = pooled_rmse(
        rolling_rmse[indices], weights
    )

    original_m = pooled_mae(
        original_mae[indices], weights
    )

    fixed_m = pooled_mae(
        fixed_mae[indices], weights
    )

    rolling_m = pooled_mae(
        rolling_mae[indices], weights
    )

    return {
        "fixed_rmse_improvement": original_r - fixed_r,
        "rolling_rmse_improvement": original_r - rolling_r,
        "rolling_additional_rmse_improvement": fixed_r - rolling_r,
        "fixed_mae_improvement": original_m - fixed_m,
        "rolling_mae_improvement": original_m - rolling_m,
        "rolling_additional_mae_improvement": fixed_m - rolling_m,
    }


# ==================================================
# OBSERVED FULL-PERIOD RESULTS
# ==================================================

all_indices = np.arange(n_days)

observed = calculate_comparisons(all_indices)


# ==================================================
# MOVING-BLOCK BOOTSTRAP
# ==================================================

print("\nStarting block-length sensitivity analysis...")

alpha = 1 - CONFIDENCE_LEVEL / 100

all_details = []
all_summaries = []

for block_length in BLOCK_LENGTHS:

    if block_length > n_days:
        raise ValueError(
            f"Block length {block_length} exceeds "
            f"evaluation days {n_days}."
        )

    print(
        f"\nRunning {N_ITERATIONS:,} iterations "
        f"with block length {block_length} days..."
    )

    rng = np.random.default_rng(
        RANDOM_STATE + block_length
    )

    possible_starts = np.arange(
        0,
        n_days - block_length + 1,
    )

    bootstrap_values = {
        metric: []
        for metric in observed
    }

    for iteration in range(1, N_ITERATIONS + 1):

        sampled_indices = []

        # Sample consecutive blocks until n_days
        # observations have been selected.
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

        result = calculate_comparisons(
            sampled_indices
        )

        for metric, value in result.items():
            bootstrap_values[metric].append(value)

    # Save detailed bootstrap distributions.
    block_details = pd.DataFrame(
        bootstrap_values
    )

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

    # Calculate confidence intervals.
    for metric, observed_value in observed.items():

        values = np.asarray(
            bootstrap_values[metric]
        )

        lower, upper = np.quantile(
            values,
            [alpha / 2, 1 - alpha / 2],
        )

        all_summaries.append({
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
        })


# ==================================================
# SAVE REPORTS
# ==================================================

details_df = pd.concat(
    all_details,
    ignore_index=True,
)

summary_df = pd.DataFrame(
    all_summaries
)

details_df.to_csv(
    DETAIL_OUTPUT,
    index=False,
)

summary_df.to_csv(
    SUMMARY_OUTPUT,
    index=False,
)


# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\nBLOCK-LENGTH SENSITIVITY RESULTS")
print("--------------------------------")

print("Evaluation days:", n_days)
print("Evaluation samples:", int(samples.sum()))
print("Block lengths:", BLOCK_LENGTHS)
print("Iterations per block length:", N_ITERATIONS)

print("\nObserved pooled RMSE:")

print(
    f"Original: "
    f"{pooled_rmse(original_rmse, samples):.6f}"
)

print(
    f"Fixed: "
    f"{pooled_rmse(fixed_rmse, samples):.6f}"
)

print(
    f"Rolling: "
    f"{pooled_rmse(rolling_rmse, samples):.6f}"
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
print("- Positive improvement means lower error.")
print("- CI entirely above zero supports improvement.")
print("- CI containing zero indicates uncertainty.")
print(
    "- Bootstrap probability is descriptive, "
    "not a conventional p-value."
)

print("\nReports saved:")
print(DETAIL_OUTPUT.resolve())
print(SUMMARY_OUTPUT.resolve())

print("\nBlock-length sensitivity analysis completed.")
