import numpy as np
from scipy.stats import ks_2samp

from load_data import load_dataset
import pandas as pd
from pathlib import Path

# 1. Load dataset
x_num, x_cat, x_bin, timestamps, y = load_dataset()


# 2. Divide data into reference and current windows
reference_mask = timestamps < "2023-11-23"
current_mask = timestamps >= "2023-11-23"

print("Reference Window:", reference_mask.sum())
print("Current Window:", current_mask.sum())
print("Total Rows:", len(timestamps))

print(
    "Rows match:",
    reference_mask.sum() + current_mask.sum() == len(timestamps)
)


# 3. Detect missingness drift
reference_missing = (
    np.isnan(x_num[reference_mask]).mean(axis=0) * 100
)

current_missing = (
    np.isnan(x_num[current_mask]).mean(axis=0) * 100
)

missingness_change = current_missing - reference_missing

affected_features = np.where(missingness_change > 20)[0]

print("\nFeatures with significant missingness increase:")
print("Total affected features:", len(affected_features))

for feature in affected_features:
    print(
        f"Feature {feature}: "
        f"{reference_missing[feature]:.2f}% -> "
        f"{current_missing[feature]:.2f}% "
        f"(Change: +{missingness_change[feature]:.2f} pp)"
    )


# 4. Detect numerical distribution drift using KS test
results = []

for i in range(x_num.shape[1]):

    ref_values = x_num[reference_mask, i]
    cur_values = x_num[current_mask, i]

    # Remove missing values
    ref_values = ref_values[~np.isnan(ref_values)]
    cur_values = cur_values[~np.isnan(cur_values)]

    if len(ref_values) == 0 or len(cur_values) == 0:
        continue

    statistic, p_value = ks_2samp(ref_values, cur_values)

    current_coverage = len(cur_values) / current_mask.sum()

    results.append({
        "feature": i,
        "reference_count": len(ref_values),
        "current_count": len(cur_values),
        "ks_statistic": statistic,
        "p_value": p_value,
        "current_coverage": current_coverage * 100,
        "low_coverage": current_coverage < 0.10
    })


# 5. Display top 10 distribution changes
results.sort(
    key=lambda x: x["ks_statistic"],
    reverse=True
)

print("\nTop 10 Numerical Distribution Changes:")

for result in results[:10]:
    print(
        f"Feature {result['feature']} | "
        f"KS: {result['ks_statistic']:.4f} | "
        f"Current Coverage: {result['current_coverage']:.2f}% | "
        f"Low Coverage: {result['low_coverage']}"
    )

# 6. Generate structured feature drift report

report = pd.DataFrame(results)

# Add missingness statistics
report["reference_missingness"] = reference_missing[report["feature"].values]
report["current_missingness"] = current_missing[report["feature"].values]

report["missingness_change"] = (
    report["current_missingness"] -
    report["reference_missingness"]
)

# Create reports directory if it does not exist
report_dir = Path(__file__).resolve().parent.parent / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

# Save report
report_path = report_dir / "feature_drift_report.csv"
report.to_csv(report_path, index=False)

print("\nDiagnostic report saved successfully!")
print("Location:", report_path)
print("Total features reported:", len(report))
