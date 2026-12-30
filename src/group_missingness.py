
import numpy as np
import pandas as pd
from pathlib import Path

from load_data import load_dataset


# 1. Load dataset
x_num, x_cat, x_bin, timestamps, y = load_dataset()


# 2. Identify current window
reference_mask = timestamps < "2023-11-23"
current_mask = timestamps >= "2023-11-23"

current_data = x_num[current_mask]


# 3. Create missingness masks
# True = value is missing, False = value is available
missing_masks = np.isnan(current_data)


# 4. Group features having identical missingness patterns
groups = {}

for feature_idx in range(missing_masks.shape[1]):

    pattern = missing_masks[:, feature_idx].tobytes()

    if pattern not in groups:
        groups[pattern] = []

    groups[pattern].append(feature_idx)


# 5. Keep groups containing more than one feature
identical_groups = [
    features
    for features in groups.values()
    if len(features) > 1
]


# 6. Display results
print("Total numerical features:", x_num.shape[1])
print("Total identical missingness groups:", len(identical_groups))

print("\nIdentical Missingness Groups:")

for i, features in enumerate(identical_groups, start=1):
    print(f"Group {i}: {features}")
    print("Number of features:", len(features))


# 7. Save structured report
report_rows = []

for group_id, features in enumerate(identical_groups, start=1):

    for feature in features:
        report_rows.append({
            "group_id": group_id,
            "feature": feature,
            "group_size": len(features)
        })


report = pd.DataFrame(report_rows)

report_dir = Path(__file__).resolve().parent.parent / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

report_path = report_dir / "missingness_groups.csv"
report.to_csv(report_path, index=False)

print("\nGrouping report saved successfully!")
print("Location:", report_path)
