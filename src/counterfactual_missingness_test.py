
import joblib
import numpy as np
import pandas as pd

from experiment_protocol import (
    PROJECT_ROOT,
    load_experiment_data,
    get_experiment_indices,
    prepare_features,
)


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

N_REPEATS = 30
RANDOM_STATE = 42

# Previously identified post-drift co-missingness groups.
MISSINGNESS_GROUPS = [
    [76, 77, 78, 79, 80, 91, 92, 93, 94, 95,
     96, 97, 98, 99, 100, 101, 102, 103, 104, 105],

    [81, 82, 83, 84, 85],
    [86, 87, 88, 89, 90],
    [106, 109],
    [107, 108, 110, 116, 121],
    [111, 112, 113, 114, 115],
    [117, 118, 119, 120],
]

AFFECTED_FEATURES = sorted({
    feature
    for group in MISSINGNESS_GROUPS
    for feature in group
})


# --------------------------------------------------
# 2. LOAD DATA AND SHARED EXPERIMENT SPLIT
# --------------------------------------------------

print("Loading dataset...")

x_num, x_cat, x_bin, timestamps, y = load_experiment_data()

train_indices, val_indices, test_indices, boundary = (
    get_experiment_indices(timestamps)
)

print("\nEXPERIMENT SPLIT")
print("----------------")
print("Boundary:", boundary)
print("Validation samples:", len(val_indices))
print("Post-drift test samples:", len(test_indices))


# --------------------------------------------------
# 3. VALIDATE FEATURE GROUPS
# --------------------------------------------------

if len(AFFECTED_FEATURES) != 46:
    raise ValueError(
        f"Expected 46 affected features, found {len(AFFECTED_FEATURES)}"
    )

if max(AFFECTED_FEATURES) >= x_num.shape[1]:
    raise ValueError("Invalid numerical feature index.")

print("\nAffected numerical features:", len(AFFECTED_FEATURES))
print("Missingness groups:", len(MISSINGNESS_GROUPS))


# --------------------------------------------------
# 4. BUILD VALIDATION AND POST-DRIFT MATRICES
# --------------------------------------------------

X_pre = prepare_features(
    x_num, x_cat, x_bin, val_indices
).copy()

y_pre = y[val_indices]

X_post = prepare_features(
    x_num, x_cat, x_bin, test_indices
)

post_numeric = x_num[test_indices][:, AFFECTED_FEATURES]

# Empirical joint missingness templates for the 46 features.
post_mask_templates = np.isnan(post_numeric)

# Desired marginal missingness rates.
post_feature_rates = post_mask_templates.mean(axis=0)

# Existing pre-drift missingness rates.
pre_feature_rates = np.isnan(
    X_pre[:, AFFECTED_FEATURES]
).mean(axis=0)


# --------------------------------------------------
# 5. CHECK WHETHER TARGET RATES ARE ACHIEVABLE
# --------------------------------------------------

tolerance = 1e-10

unachievable = (
    pre_feature_rates > post_feature_rates + tolerance
)

if np.any(unachievable):
    problem_features = np.array(AFFECTED_FEATURES)[unachievable]

    raise ValueError(
        "Some pre-drift feature missingness rates already exceed "
        "their post-drift targets. Exact reproduction without "
        f"unmasking is impossible. Features: {problem_features.tolist()}"
    )

# Additional masking probability conditional on a feature
# currently being observed.
additional_probs = (
    (post_feature_rates - pre_feature_rates)
    / (1.0 - pre_feature_rates)
)

# For empirical templates, retain a sampled missing value
# with a calibrated probability.
group_retention_probs = np.divide(
    additional_probs,
    post_feature_rates,
    out=np.zeros_like(additional_probs),
    where=post_feature_rates > 0,
)

if np.any(group_retention_probs > 1.0 + tolerance):
    raise ValueError(
        "Group-pattern calibration requires probabilities above 1."
    )

group_retention_probs = np.clip(
    group_retention_probs, 0.0, 1.0
)


# --------------------------------------------------
# 6. LOAD FROZEN MODEL AND BASELINE PERFORMANCE
# --------------------------------------------------

print("\nLoading group-aware baseline model...")

model = joblib.load(MODEL_PATH)

original_predictions = model.predict(X_pre)

original_rmse = np.sqrt(
    np.mean((y_pre - original_predictions) ** 2)
)

actual_post_predictions = model.predict(X_post)

actual_post_rmse = np.sqrt(
    np.mean((y[test_indices] - actual_post_predictions) ** 2)
)

print("\nBASELINE PERFORMANCE")
print("--------------------")
print("Pre-drift validation RMSE:", round(original_rmse, 5))
print("Actual post-drift test RMSE:", round(actual_post_rmse, 5))


# --------------------------------------------------
# 7. DISPLAY MASKING TARGETS
# --------------------------------------------------

print("\nMISSINGNESS CALIBRATION")
print("-----------------------")
print(
    "Mean pre-drift affected-feature missingness:",
    round(pre_feature_rates.mean() * 100, 3), "%"
)
print(
    "Mean post-drift affected-feature missingness:",
    round(post_feature_rates.mean() * 100, 3), "%"
)


# --------------------------------------------------
# 8. COUNTERFACTUAL EXPERIMENT
# --------------------------------------------------

rng = np.random.default_rng(RANDOM_STATE)

experiment_rows = []
feature_rate_rows = []

existing_mask = np.isnan(
    X_pre[:, AFFECTED_FEATURES]
)

for repeat in range(N_REPEATS):

    # ----------------------------------------------
    # A. INDEPENDENT RANDOM MASKING
    # ----------------------------------------------

    X_random = X_pre.copy()

    random_mask = (
        rng.random(
            (len(X_pre), len(AFFECTED_FEATURES))
        ) < additional_probs
    )

    final_random_mask = existing_mask | random_mask

    X_random[:, AFFECTED_FEATURES] = np.where(
        final_random_mask,
        np.nan,
        X_random[:, AFFECTED_FEATURES],
    )

    random_predictions = model.predict(X_random)

    random_rmse = np.sqrt(
        np.mean((y_pre - random_predictions) ** 2)
    )

    random_achieved_rates = final_random_mask.mean(axis=0)

    experiment_rows.append({
        "repeat": repeat + 1,
        "condition": "independent_random",
        "rmse": random_rmse,
        "rmse_increase": random_rmse - original_rmse,
        "overall_numeric_missingness_pct": (
            np.isnan(X_random[:, :x_num.shape[1]]).mean() * 100
        ),
        "overall_all_feature_missingness_pct": (
            np.isnan(X_random).mean() * 100
        ),
        "affected_missingness_pct": (
            random_achieved_rates.mean() * 100
        ),
        "max_abs_feature_rate_error": (
            np.max(np.abs(random_achieved_rates - post_feature_rates))
        ),
    })

    for j, feature in enumerate(AFFECTED_FEATURES):
        feature_rate_rows.append({
            "repeat": repeat + 1,
            "condition": "independent_random",
            "feature_index": feature,
            "pre_missingness_pct": pre_feature_rates[j] * 100,
            "target_post_missingness_pct": post_feature_rates[j] * 100,
            "achieved_missingness_pct": random_achieved_rates[j] * 100,
        })

    # ----------------------------------------------
    # B. EMPIRICAL GROUP-PATTERN MASKING
    # ----------------------------------------------

    X_group = X_pre.copy()

    sampled_rows = rng.integers(
        0,
        len(post_mask_templates),
        size=len(X_pre),
    )

    sampled_templates = post_mask_templates[sampled_rows]

    # Thin the sampled templates feature-wise to calibrate
    # their marginal rates while retaining existing missingness.
    thinning_mask = (
        rng.random(sampled_templates.shape)
        < group_retention_probs
    )

    additional_group_mask = sampled_templates & thinning_mask

    final_group_mask = existing_mask | additional_group_mask

    X_group[:, AFFECTED_FEATURES] = np.where(
        final_group_mask,
        np.nan,
        X_group[:, AFFECTED_FEATURES],
    )

    group_predictions = model.predict(X_group)

    group_rmse = np.sqrt(
        np.mean((y_pre - group_predictions) ** 2)
    )

    group_achieved_rates = final_group_mask.mean(axis=0)

    experiment_rows.append({
        "repeat": repeat + 1,
        "condition": "empirical_group_pattern",
        "rmse": group_rmse,
        "rmse_increase": group_rmse - original_rmse,
        "overall_numeric_missingness_pct": (
            np.isnan(X_group[:, :x_num.shape[1]]).mean() * 100
        ),
        "overall_all_feature_missingness_pct": (
            np.isnan(X_group).mean() * 100
        ),
        "affected_missingness_pct": (
            group_achieved_rates.mean() * 100
        ),
        "max_abs_feature_rate_error": (
            np.max(np.abs(group_achieved_rates - post_feature_rates))
        ),
    })

    for j, feature in enumerate(AFFECTED_FEATURES):
        feature_rate_rows.append({
            "repeat": repeat + 1,
            "condition": "empirical_group_pattern",
            "feature_index": feature,
            "pre_missingness_pct": pre_feature_rates[j] * 100,
            "target_post_missingness_pct": post_feature_rates[j] * 100,
            "achieved_missingness_pct": group_achieved_rates[j] * 100,
        })

    print(f"Completed repeat {repeat + 1}/{N_REPEATS}")


# --------------------------------------------------
# 9. SAVE DETAILED RESULTS
# --------------------------------------------------

results = pd.DataFrame(experiment_rows)

detail_path = (
    REPORT_DIR / "counterfactual_missingness_results_group_aware.csv"
)

results.to_csv(detail_path, index=False)

feature_rates = pd.DataFrame(feature_rate_rows)

feature_rate_path = (
    REPORT_DIR / "counterfactual_feature_rates_group_aware.csv"
)

feature_rates.to_csv(feature_rate_path, index=False)


# --------------------------------------------------
# 10. EXPERIMENT SUMMARY
# --------------------------------------------------

summary = (
    results.groupby("condition")
    .agg(
        repeats=("repeat", "count"),
        mean_rmse=("rmse", "mean"),
        std_rmse=("rmse", "std"),
        mean_rmse_increase=("rmse_increase", "mean"),
        mean_numeric_missingness=(
            "overall_numeric_missingness_pct", "mean"
        ),
        mean_affected_missingness=(
            "affected_missingness_pct", "mean"
        ),
        mean_max_feature_rate_error=(
            "max_abs_feature_rate_error", "mean"
        ),
    )
    .reset_index()
)

summary.insert(0, "baseline_rmse", original_rmse)
summary.insert(1, "actual_post_drift_rmse", actual_post_rmse)

summary_path = (
    REPORT_DIR / "counterfactual_missingness_summary_group_aware.csv"
)

summary.to_csv(summary_path, index=False)


# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== COUNTERFACTUAL EXPERIMENT ==========")

print("\nBaseline validation RMSE:", round(original_rmse, 5))
print("Actual post-drift test RMSE:", round(actual_post_rmse, 5))

print("\nEXPERIMENT SUMMARY")
print(summary.round(5).to_string(index=False))

print("\nFEATURE-RATE CALIBRATION")
print(
    feature_rates.groupby("condition")[
        ["target_post_missingness_pct", "achieved_missingness_pct"]
    ].mean().round(4)
)

print("\nReports saved:")
print(detail_path.resolve())
print(summary_path.resolve())
print(feature_rate_path.resolve())
