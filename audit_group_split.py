from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "delivery-eta"

x_meta = np.load(DATA_DIR / "x_meta.npy")
timestamps = pd.to_datetime(x_meta[:, 0], unit="us", utc=True)

event_date = pd.Timestamp("2023-11-23", tz="UTC")

pre = timestamps[timestamps < event_date]
post = timestamps[timestamps >= event_date]

# Count observations at each unique timestamp
counts = pre.value_counts().sort_index()

target_train = int(len(pre) * 0.8)

# Candidate boundaries: cumulative sample counts
cumulative = counts.cumsum()
position = np.abs(cumulative.values - target_train).argmin()

boundary = cumulative.index[position]

train_mask = (timestamps < event_date) & (timestamps <= boundary)
val_mask = (timestamps < event_date) & (timestamps > boundary)
test_mask = timestamps >= event_date

print("===== GROUP-AWARE SPLIT =====")
print("Boundary:", boundary)
print("Train:", train_mask.sum())
print("Validation:", val_mask.sum())
print("Test:", test_mask.sum())

print("\n===== VALIDATION =====")
print("Train last:", timestamps[train_mask].max())
print("Validation first:", timestamps[val_mask].min())
print("Same timestamp overlap:",
      len(set(timestamps[train_mask]) & set(timestamps[val_mask])))

print("\n===== COVERAGE =====")
print("Total:", train_mask.sum() + val_mask.sum() + test_mask.sum())
print("Original:", len(timestamps))
print("Target train count:", target_train)
print("Train count difference:", train_mask.sum() - target_train)
