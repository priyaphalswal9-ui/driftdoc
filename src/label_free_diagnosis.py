
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

from experiment_protocol import (
    PROJECT_ROOT,
    DATA_DIR,
    get_experiment_indices,
    prepare_features,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)

GROUND_TRUTH_PATH = (
    PROJECT_ROOT
    / "reports"
    / "daily_residual_report_group_aware.csv"
)

OUTPUT_INDICATORS = (
    PROJECT_ROOT / "reports" / "label_free_daily_indicators.csv"
)

OUTPUT_EVALUATION = (
    PROJECT_ROOT / "reports" / "label_free_diagnosis_evaluation.csv"
)

OUTPUT_SUMMARY = (
    PROJECT_ROOT / "reports" / "label_free_diagnosis_summary.md"
)

EVENT_DATE = pd.Timestamp("2023-11-23", tz="UTC")

FEATURE_114_INDEX = 114

REFERENCE_SAMPLE_SIZE = 10000
DAILY_SAMPLE_SIZE = 5000

RANDOM_SEED = 42

# Exploratory alert thresholds
MISSINGNESS_Z_THRESHOLD = 3.0
LOW_COVERAGE_RATIO = 0.50
LOW_COVERAGE_FEATURE_COUNT = 5
PREDICTION_KS_P_THRESHOLD = 0.01

# Retrospective degradation threshold
DEGRADATION_SD_MULTIPLIER = 2.0

# Use asymptotic KS p-value calculation.
# KS statistic D remains the same.
KS_METHOD = "asymp"


# ============================================================
# 2. OUTPUT AND INPUT SAFETY CHECKS
# ============================================================

output_paths = [
    OUTPUT_INDICATORS,
    OUTPUT_EVALUATION,
    OUTPUT_SUMMARY,
]

existing_outputs = [
    path for path in output_paths if path.exists()
]

if existing_outputs:
    print("\nSTOP: Existing output files detected.")

    for path in existing_outputs:
        print(f"  {path}")

    raise FileExistsError(
        "Preserve existing research outputs before rerunning."
    )


required_files = [
    MODEL_PATH,
    GROUND_TRUTH_PATH,
    DATA_DIR / "x_num.npy",
    DATA_DIR / "x_cat.npy",
    DATA_DIR / "x_bin.npy",
    DATA_DIR / "x_meta.npy",
]

missing_files = [
    path for path in required_files if not path.exists()
]

if missing_files:
    raise FileNotFoundError(
        "Required files missing:\n"
        + "\n".join(str(path) for path in missing_files)
    )


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def sample_values(values, max_size, rng):
    """Return finite values with an optional random sample cap."""

    values = np.asarray(values)
    values = values[np.isfinite(values)]

    if len(values) > max_size:
        selected = rng.choice(
            len(values),
            size=max_size,
            replace=False,
        )

        values = values[selected]

    return values


def safe_ks(reference, current):
    """Two-sample KS statistic with asymptotic p-value."""

    reference = np.asarray(reference)
    current = np.asarray(current)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) < 20 or len(current) < 20:
        return np.nan, np.nan

    result = ks_2samp(
        reference,
        current,
        method=KS_METHOD,
    )

    return (
        float(result.statistic),
        float(result.pvalue),
    )


def safe_spearman(x, y):
    """Calculate Spearman correlation safely."""

    x = pd.to_numeric(
        pd.Series(x),
        errors="coerce",
    )

    y = pd.to_numeric(
        pd.Series(y),
        errors="coerce",
    )

    valid = x.notna() & y.notna()

    x = x[valid]
    y = y[valid]

    if (
        len(x) < 3
        or x.nunique() < 2
        or y.nunique() < 2
    ):
        return np.nan, np.nan

    result = spearmanr(x, y)

    return (
        float(result.statistic),
        float(result.pvalue),
    )


def markdown_table(frame):
    """Create a Markdown table from a DataFrame."""

    display = frame.copy()

    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(
                lambda value: (
                    f"{value:.5f}"
                    if pd.notna(value)
                    else "NA"
                )
            )

    headers = [str(column) for column in display.columns]

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in display.astype(str).values.tolist():
        lines.append(
            "| " + " | ".join(row) + " |"
        )

    return "\n".join(lines)


# ============================================================
# 4. STAGE A — LABEL-FREE MONITORING
# ============================================================

print("\n" + "=" * 65)
print("STAGE A: LABEL-FREE MONITORING")
print("=" * 65)

print("\nLoading feature data only.")
print("Target labels are NOT loaded in Stage A.")

x_num = np.load(DATA_DIR / "x_num.npy")
x_cat = np.load(DATA_DIR / "x_cat.npy")
x_bin = np.load(DATA_DIR / "x_bin.npy")
x_meta = np.load(DATA_DIR / "x_meta.npy")

timestamps = pd.to_datetime(
    x_meta[:, 0],
    unit="us",
    utc=True,
)

(
    train_indices,
    val_indices,
    test_indices,
    boundary,
) = get_experiment_indices(timestamps)

print(f"Training reference rows: {len(train_indices):,}")
print(f"Pre-event validation rows: {len(val_indices):,}")
print(f"Post-event monitoring rows: {len(test_indices):,}")
print(f"Group-aware boundary: {boundary}")


# ------------------------------------------------------------
# 4.1 Reference period
# ------------------------------------------------------------

reference_indices = val_indices

monitor_indices = np.concatenate([
    val_indices,
    test_indices,
])

model = joblib.load(MODEL_PATH)

print("\nGenerating predictions without target labels...")

X_reference = prepare_features(
    x_num,
    x_cat,
    x_bin,
    reference_indices,
)

X_monitor = prepare_features(
    x_num,
    x_cat,
    x_bin,
    monitor_indices,
)

reference_predictions = model.predict(X_reference)

monitor_predictions = model.predict(X_monitor)

del X_reference
del X_monitor

print("Predictions generated.")


# ------------------------------------------------------------
# 4.2 Reference missingness statistics
# ------------------------------------------------------------

reference_missingness = np.isnan(
    x_num[reference_indices]
).mean(axis=1)

reference_missingness_mean = float(
    reference_missingness.mean()
)

reference_missingness_std = float(
    reference_missingness.std(ddof=1)
)

reference_feature_coverage = np.mean(
    ~np.isnan(x_num[reference_indices]),
    axis=0,
)

feature_114_reference_coverage = float(
    reference_feature_coverage[FEATURE_114_INDEX]
)

print(
    "Reference average row missingness: "
    f"{reference_missingness_mean * 100:.3f}%"
)

print(
    "Feature 114 reference coverage: "
    f"{feature_114_reference_coverage * 100:.3f}%"
)


# ------------------------------------------------------------
# 4.3 Prepare reference prediction sample
# ------------------------------------------------------------

rng = np.random.default_rng(RANDOM_SEED)

reference_prediction_sample = sample_values(
    reference_predictions,
    REFERENCE_SAMPLE_SIZE,
    rng,
)


# ------------------------------------------------------------
# 4.4 Prepare reference feature samples ONCE
# ------------------------------------------------------------

print("\nPreparing reference feature samples...")

reference_feature_samples = []

for feature_index in range(x_num.shape[1]):

    values = sample_values(
        x_num[reference_indices, feature_index],
        REFERENCE_SAMPLE_SIZE,
        rng,
    )

    reference_feature_samples.append(values)

print(
    f"Prepared samples for {len(reference_feature_samples)} features."
)


# ------------------------------------------------------------
# 4.5 Build monitoring DataFrame
# ------------------------------------------------------------

monitor_timestamps = timestamps[monitor_indices]

monitor_dates = monitor_timestamps.normalize()

monitor_frame = pd.DataFrame({
    "date": monitor_dates,
    "prediction": monitor_predictions,
    "row_missingness": np.isnan(
        x_num[monitor_indices]
    ).mean(axis=1),
    "original_index": monitor_indices,
})

monitor_frame["period"] = np.where(
    monitor_frame["date"] < EVENT_DATE,
    "pre-drift-validation",
    "post-drift",
)


# ------------------------------------------------------------
# 4.6 Calculate daily indicators
# ------------------------------------------------------------

daily_records = []

total_days = monitor_frame["date"].nunique()

print("\nCalculating daily label-free indicators...")
print(f"Total monitoring days: {total_days}")
print(f"Features per day: {x_num.shape[1]}")
print(f"KS method: {KS_METHOD}")

for day_number, (date, group) in enumerate(
    monitor_frame.groupby("date", sort=True),
    start=1,
):

    day_indices = group["original_index"].to_numpy()

    day_predictions = group["prediction"].to_numpy()

    day_missingness = group["row_missingness"].to_numpy()

    day_feature_matrix = x_num[day_indices]

    daily_feature_coverage = np.mean(
        ~np.isnan(day_feature_matrix),
        axis=0,
    )

    # --------------------------------------------------------
    # Feature coverage changes
    # --------------------------------------------------------

    eligible_features = (
        reference_feature_coverage >= 0.20
    )

    low_coverage_features = (
        eligible_features
        & (
            daily_feature_coverage
            < LOW_COVERAGE_RATIO
            * reference_feature_coverage
        )
    )

    low_coverage_feature_count = int(
        low_coverage_features.sum()
    )

    feature_114_coverage = float(
        daily_feature_coverage[FEATURE_114_INDEX]
    )

    # --------------------------------------------------------
    # Prediction distribution shift
    # --------------------------------------------------------

    prediction_ks_stat, prediction_ks_p = safe_ks(
        reference_prediction_sample,
        day_predictions,
    )

    # --------------------------------------------------------
    # Feature distribution shift
    # --------------------------------------------------------

    feature_ks_statistics = []

    for feature_index in range(x_num.shape[1]):

        reference_values = reference_feature_samples[
            feature_index
        ]

        current_values = sample_values(
            day_feature_matrix[:, feature_index],
            DAILY_SAMPLE_SIZE,
            rng,
        )

        if (
            len(reference_values) < 20
            or len(current_values) < 20
        ):
            continue

        result = ks_2samp(
            reference_values,
            current_values,
            method=KS_METHOD,
        )

        feature_ks_statistics.append(
            float(result.statistic)
        )

    if feature_ks_statistics:

        feature_ks_array = np.asarray(
            feature_ks_statistics
        )

        mean_feature_ks = float(
            np.mean(feature_ks_array)
        )

        fraction_feature_ks_large = float(
            np.mean(feature_ks_array >= 0.20)
        )

    else:

        mean_feature_ks = np.nan
        fraction_feature_ks_large = np.nan

    # --------------------------------------------------------
    # Alert components
    # --------------------------------------------------------

    missingness_alert = (
        np.mean(day_missingness)
        > (
            reference_missingness_mean
            + MISSINGNESS_Z_THRESHOLD
            * reference_missingness_std
        )
    )

    low_coverage_alert = (
        low_coverage_feature_count
        >= LOW_COVERAGE_FEATURE_COUNT
    )

    feature_114_alert = (
        feature_114_coverage
        < (
            LOW_COVERAGE_RATIO
            * feature_114_reference_coverage
        )
    )

    prediction_shift_alert = (
        pd.notna(prediction_ks_p)
        and prediction_ks_p < PREDICTION_KS_P_THRESHOLD
    )

    label_free_alert = any([
        missingness_alert,
        low_coverage_alert,
        feature_114_alert,
        prediction_shift_alert,
    ])

    # --------------------------------------------------------
    # Save daily record in memory
    # --------------------------------------------------------

    daily_records.append({

        "date": date,

        "period": group["period"].iloc[0],

        "samples": len(group),

        "avg_numeric_missingness_pct":
            float(np.mean(day_missingness) * 100),

        "feature_114_coverage_pct":
            feature_114_coverage * 100,

        "low_coverage_feature_count":
            low_coverage_feature_count,

        "prediction_mean":
            float(np.mean(day_predictions)),

        "prediction_std":
            float(np.std(day_predictions, ddof=1)),

        "prediction_p10":
            float(np.quantile(day_predictions, 0.10)),

        "prediction_median":
            float(np.median(day_predictions)),

        "prediction_p90":
            float(np.quantile(day_predictions, 0.90)),

        "prediction_ks_stat":
            prediction_ks_stat,

        "prediction_ks_p":
            prediction_ks_p,

        "mean_feature_ks_stat":
            mean_feature_ks,

        "fraction_features_ks_ge_0_20":
            fraction_feature_ks_large,

        "missingness_alert":
            bool(missingness_alert),

        "low_coverage_alert":
            bool(low_coverage_alert),

        "feature_114_alert":
            bool(feature_114_alert),

        "prediction_shift_alert":
            bool(prediction_shift_alert),

        "label_free_alert":
            bool(label_free_alert),

    })

    if (
        day_number == 1
        or day_number % 5 == 0
        or day_number == total_days
    ):

        print(
            f"Processed day {day_number}/{total_days}: "
            f"{date.date()}"
        )


# ------------------------------------------------------------
# 4.7 Save Stage A output
# ------------------------------------------------------------

indicators = pd.DataFrame(daily_records)

indicators = indicators.sort_values(
    "date"
).reset_index(drop=True)

indicators.to_csv(
    OUTPUT_INDICATORS,
    index=False,
)

print("\nStage A completed successfully.")

print(f"Indicators saved: {OUTPUT_INDICATORS}")

print("\nLabel-free alert counts:")

print(
    indicators.groupby("period")["label_free_alert"]
    .agg(["count", "sum"])
)


# ============================================================
# 5. STAGE B — RETROSPECTIVE VALIDATION
# ============================================================

print("\n" + "=" * 65)
print("STAGE B: RETROSPECTIVE VALIDATION")
print("=" * 65)

print("\nLoading ground-truth daily performance report...")

ground_truth = pd.read_csv(
    GROUND_TRUTH_PATH,
    parse_dates=["date"],
)

required_columns = {
    "date",
    "period",
    "rmse",
    "mae",
    "samples",
}

missing_columns = (
    required_columns - set(ground_truth.columns)
)

if missing_columns:
    raise ValueError(
        f"Ground-truth report missing columns: {missing_columns}"
    )

ground_truth = ground_truth[
    ["date", "period", "rmse", "mae", "samples"]
].copy()

ground_truth["date"] = pd.to_datetime(
    ground_truth["date"],
    utc=True,
)

indicators["date"] = pd.to_datetime(
    indicators["date"],
    utc=True,
)

evaluation = indicators.merge(
    ground_truth,
    on=["date", "period"],
    how="left",
    validate="one_to_one",
)

if evaluation["rmse"].isna().any():

    missing_dates = evaluation.loc[
        evaluation["rmse"].isna(),
        "date",
    ].astype(str).tolist()

    raise ValueError(
        "Ground-truth RMSE missing for dates: "
        + ", ".join(missing_dates[:10])
    )


# ------------------------------------------------------------
# 5.1 Reference degradation threshold
# ------------------------------------------------------------

pre_evaluation = evaluation[
    evaluation["period"] == "pre-drift-validation"
].copy()

post_evaluation = evaluation[
    evaluation["period"] == "post-drift"
].copy()

if len(pre_evaluation) < 3:
    raise ValueError(
        "Insufficient pre-drift days for threshold estimation."
    )

if len(post_evaluation) == 0:
    raise ValueError(
        "No post-event evaluation days found."
    )

pre_rmse_mean = float(
    pre_evaluation["rmse"].mean()
)

pre_rmse_std = float(
    pre_evaluation["rmse"].std(ddof=1)
)

degradation_threshold = (
    pre_rmse_mean
    + DEGRADATION_SD_MULTIPLIER * pre_rmse_std
)

evaluation["degraded_day"] = (
    evaluation["rmse"] > degradation_threshold
)

evaluation["rmse_increase_vs_pre_mean_pct"] = (
    (
        evaluation["rmse"] / pre_rmse_mean
    ) - 1
) * 100


# ------------------------------------------------------------
# 5.2 Post-event alert confusion matrix
# ------------------------------------------------------------

post_evaluation = evaluation[
    evaluation["period"] == "post-drift"
].copy()

tp = int(
    (
        post_evaluation["label_free_alert"]
        & post_evaluation["degraded_day"]
    ).sum()
)

fp = int(
    (
        post_evaluation["label_free_alert"]
        & ~post_evaluation["degraded_day"]
    ).sum()
)

fn = int(
    (
        ~post_evaluation["label_free_alert"]
        & post_evaluation["degraded_day"]
    ).sum()
)

tn = int(
    (
        ~post_evaluation["label_free_alert"]
        & ~post_evaluation["degraded_day"]
    ).sum()
)

precision = (
    tp / (tp + fp)
    if tp + fp > 0
    else np.nan
)

recall = (
    tp / (tp + fn)
    if tp + fn > 0
    else np.nan
)

specificity = (
    tn / (tn + fp)
    if tn + fp > 0
    else np.nan
)

f1 = (
    2 * precision * recall / (precision + recall)
    if (
        pd.notna(precision)
        and pd.notna(recall)
        and precision + recall > 0
    )
    else np.nan
)


# ------------------------------------------------------------
# 5.3 Pre-event false alerts
# ------------------------------------------------------------

pre_false_alerts = int(
    pre_evaluation["label_free_alert"].sum()
)


# ------------------------------------------------------------
# 5.4 First alert and detection delay
# ------------------------------------------------------------

first_alert_dates = post_evaluation.loc[
    post_evaluation["label_free_alert"],
    "date",
]

if len(first_alert_dates) > 0:

    first_alert_date = first_alert_dates.min()

    detection_delay_days = int(
        (
            first_alert_date - EVENT_DATE
        ).days
    )

else:

    first_alert_date = pd.NaT
    detection_delay_days = np.nan


# ------------------------------------------------------------
# 5.5 Indicator correlations with actual RMSE
# ------------------------------------------------------------

indicator_columns = [
    "avg_numeric_missingness_pct",
    "feature_114_coverage_pct",
    "low_coverage_feature_count",
    "prediction_mean",
    "prediction_std",
    "prediction_ks_stat",
    "mean_feature_ks_stat",
    "fraction_features_ks_ge_0_20",
]

correlation_records = []

for column in indicator_columns:

    rho, p_value = safe_spearman(
        post_evaluation[column],
        post_evaluation["rmse"],
    )

    correlation_records.append({

        "indicator": column,

        "spearman_rho": rho,

        "p_value": p_value,

        "post_event_days": len(post_evaluation),

    })

correlations = pd.DataFrame(
    correlation_records
)


# ------------------------------------------------------------
# 5.6 Save Stage B evaluation
# ------------------------------------------------------------

evaluation.to_csv(
    OUTPUT_EVALUATION,
    index=False,
)

print("\nRetrospective validation completed.")

print(
    f"Pre-validation daily RMSE mean: "
    f"{pre_rmse_mean:.5f}"
)

print(
    f"Pre-validation daily RMSE std: "
    f"{pre_rmse_std:.5f}"
)

print(
    f"Exploratory degradation threshold: "
    f"{degradation_threshold:.5f}"
)

print("\nPost-event alert evaluation:")

print(f"TP: {tp}")
print(f"FP: {fp}")
print(f"FN: {fn}")
print(f"TN: {tn}")

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Specificity: {specificity:.4f}")
print(f"F1: {f1:.4f}")

print(
    f"Pre-validation false-alert days: "
    f"{pre_false_alerts}"
)

if pd.notna(first_alert_date):

    print(
        f"First post-event alert: "
        f"{first_alert_date.date()}"
    )

    print(
        f"Detection delay: "
        f"{detection_delay_days} days"
    )

else:

    print("No post-event alert generated.")


print("\nIndicator correlations with post-event daily RMSE:")

print(
    correlations.to_string(index=False)
)


# ============================================================
# 6. RESEARCH SUMMARY
# ============================================================

alert_component_counts = {

    "Missingness alert days": int(
        indicators["missingness_alert"].sum()
    ),

    "Low-coverage alert days": int(
        indicators["low_coverage_alert"].sum()
    ),

    "Feature 114 alert days": int(
        indicators["feature_114_alert"].sum()
    ),

    "Prediction-shift alert days": int(
        indicators["prediction_shift_alert"].sum()
    ),

}

summary_lines = [

    "# DriftDoc: Label-Free Diagnosis and Retrospective Validation",

    "",

    "## 1. Research question",

    "",

    "Can feature and prediction distribution indicators provide "
    "useful degradation warnings before target labels become available?",

    "",

    "## 2. Experimental separation",

    "",

    "- Stage A calculates indicators without loading target labels.",
    "- Stage B validates the saved indicators against a separate "
    "ground-truth performance report.",
    "- The frozen group-aware baseline model is used.",
    "- Post-event monitoring begins on 2023-11-23 UTC.",

    "",

    "## 3. Reference statistics",

    "",

    f"- Pre-validation days: {len(pre_evaluation)}",
    f"- Post-event days: {len(post_evaluation)}",
    f"- Reference daily RMSE mean: {pre_rmse_mean:.6f}",
    f"- Reference daily RMSE standard deviation: {pre_rmse_std:.6f}",
    f"- Exploratory degradation threshold: {degradation_threshold:.6f}",

    "",

    "The threshold is defined as pre-validation mean daily RMSE "
    "plus two standard deviations. It is an exploratory evaluation "
    "rule, not a universal operational threshold.",

    "",

    "## 4. Alert rule",

    "",

    "- Average row missingness exceeds its reference mean by "
    f"{MISSINGNESS_Z_THRESHOLD:.1f} reference standard deviations.",

    f"- At least {LOW_COVERAGE_FEATURE_COUNT} eligible features have "
    f"less than {LOW_COVERAGE_RATIO:.0%} of reference coverage.",

    f"- Feature 114 coverage falls below "
    f"{LOW_COVERAGE_RATIO:.0%} of reference coverage.",

    f"- Prediction KS p-value is below "
    f"{PREDICTION_KS_P_THRESHOLD}.",

    "",

    "The KS statistic uses the asymptotic method for p-value "
    "calculation. The KS statistic itself is unchanged.",

    "",

    "## 5. Alert component counts",

]

for name, count in alert_component_counts.items():

    summary_lines.append(
        f"- {name}: {count}"
    )


summary_lines.extend([

    "",

    "## 6. Post-event alert evaluation",

    "",

    f"- True positives: {tp}",
    f"- False positives: {fp}",
    f"- False negatives: {fn}",
    f"- True negatives: {tn}",

    f"- Precision: {precision:.5f}"
    if pd.notna(precision)
    else "- Precision: NA",

    f"- Recall: {recall:.5f}"
    if pd.notna(recall)
    else "- Recall: NA",

    f"- Specificity: {specificity:.5f}"
    if pd.notna(specificity)
    else "- Specificity: NA",

    f"- F1: {f1:.5f}"
    if pd.notna(f1)
    else "- F1: NA",

    f"- Pre-validation false-alert days: {pre_false_alerts}",

    f"- First post-event alert: {first_alert_date.date()}"
    if pd.notna(first_alert_date)
    else "- First post-event alert: No alert",

    f"- Detection delay: {detection_delay_days} calendar days"
    if pd.notna(detection_delay_days)
    else "- Detection delay: Not available",

    "",

    "## 7. Indicator correlation with post-event daily RMSE",

    "",

    markdown_table(correlations),

    "",

    "Spearman correlations are descriptive associations. "
    "They do not establish causality.",

    "",

    "## 8. Limitations",

    "",

    "- Only seven pre-drift validation days are available.",
    "- Daily metrics can be noisy, especially on low-volume days.",
    "- KS p-values depend on sample size.",
    "- Feature-wise KS statistics are descriptive.",
    "- Multiple feature-wise tests are not adjusted for multiplicity.",
    "- The alert rule is exploratory and not independently calibrated.",
    "- The degradation threshold is estimated from a short reference period.",
    "- Retrospective validation does not prove live deployment performance.",
    "- Prediction standard deviation measures prediction dispersion, "
    "not model uncertainty.",
    "- Indicator correlations do not establish causation.",

    "",

    "## 9. Output files",

    "",

    f"- `{OUTPUT_INDICATORS.relative_to(PROJECT_ROOT)}`",
    f"- `{OUTPUT_EVALUATION.relative_to(PROJECT_ROOT)}`",
    f"- `{OUTPUT_SUMMARY.relative_to(PROJECT_ROOT)}`",

    "",

])


OUTPUT_SUMMARY.write_text(
    "\n".join(summary_lines),
    encoding="utf-8",
)


# ============================================================
# 7. FINAL STATUS
# ============================================================

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED SUCCESSFULLY")
print("=" * 65)

print(f"\nStage A indicators: {OUTPUT_INDICATORS}")
print(f"Stage B evaluation: {OUTPUT_EVALUATION}")
print(f"Research summary:   {OUTPUT_SUMMARY}")
