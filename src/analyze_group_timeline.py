
import numpy as np
import pandas as pd
from pathlib import Path

from load_data import load_dataset


# 1. Load dataset
x_num, x_cat, x_bin, timestamps, y = load_dataset()


# 2. Identify current window
current_mask = timestamps >= "2023-11-23"
current_data = x_num[current_mask]


# 3. Recreate identical missingness groups
missing_masks = np.isnan(current_data)

groups = {}

for feature_idx in range(missing_masks.shape[1]):
    pattern = missing_masks[:, feature_idx].tobytes()

    if pattern not in groups:
        groups[pattern] = []

    groups[pattern].append(feature_idx)


identical_groups = [
    features
    for features in groups.values()
    if len(features) > 1
]


# 4. Prepare daily timeline
dates = timestamps.date
unique_dates = sorted(set(dates))

timeline_rows = []


# 5. Calculate daily missingness for each group
for group_id, features in enumerate(identical_groups, start=1):

    for date in unique_dates:

        day_mask = dates == date

        daily_data = x_num[day_mask][:, features]

        missingness = np.isnan(daily_data).mean() * 100

        timeline_rows.append({
            "date": date,
            "group_id": group_id,
            "features": str(features),
            "feature_count": len(features),
            "total_rows": day_mask.sum(),
            "missingness_pct": missingness
        })


# 6. Create DataFrame
timeline = pd.DataFrame(timeline_rows)

timeline["missingness_pct"] = timeline["missingness_pct"].round(2)


# 7. Save report
report_dir = Path(__file__).resolve().parent.parent / "reports"
report_dir.mkdir(parents=True, exist_ok=True)

report_path = report_dir / "group_missingness_timeline.csv"

timeline.to_csv(report_path, index=False)


# 8. Display results
print("Group-wise temporal analysis completed!")

print("Total groups:", len(identical_groups))
print("Total dates:", len(unique_dates))
print("Total timeline records:", len(timeline))

print("\nDaily Missingness Timeline (Selected Groups):")

for group_id in [3, 4, 5, 8, 9]:

    group_data = timeline[timeline["group_id"] == group_id]

    print(f"\nGroup {group_id}:")
    print(
        group_data[
            ["date", "missingness_pct"]
        ].to_string(index=False)
    )


print("\nTimeline report saved successfully!")
print("Location:", report_path)
