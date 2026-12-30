from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "delivery-eta"

x_meta = np.load(DATA_DIR / "x_meta.npy")
timestamps = pd.to_datetime(x_meta[:, 0], unit="us", utc=True)

event_date = pd.Timestamp("2023-11-23", tz="UTC")

pre_indices = np.where(timestamps < event_date)[0]
post_indices = np.where(timestamps >= event_date)[0]

split_point = int(len(pre_indices) * 0.8)

train_indices = pre_indices[:split_point]
val_indices = pre_indices[split_point:]
test_indices = post_indices

print("\n===== GLOBAL TIMESTAMP ORDER =====")
print("Globally monotonic:", timestamps.is_monotonic_increasing)
print("Unique timestamps:", timestamps.nunique())
print("Total observations:", len(timestamps))

print("\n===== CUSTOM SPLIT ORDER =====")
for name, indices in [
    ("Train", train_indices),
    ("Validation", val_indices),
    ("Test", test_indices),
]:
    dates = timestamps[indices]
    print(f"\n{name}")
    print("Rows:", len(indices))
    print("Chronological:", dates.is_monotonic_increasing)
    print("Start:", dates.min())
    print("End:", dates.max())

print("\n===== SPLIT BOUNDARIES =====")
print("Train last:", timestamps[train_indices[-1]])
print("Validation first:", timestamps[val_indices[0]])
print("Validation last:", timestamps[val_indices[-1]])
print("Test first:", timestamps[test_indices[0]])

print("\n===== OVERLAP CHECK =====")
print("Train/Validation:", len(np.intersect1d(train_indices, val_indices)))
print("Train/Test:", len(np.intersect1d(train_indices, test_indices)))
print("Validation/Test:", len(np.intersect1d(val_indices, test_indices)))

all_indices = np.concatenate([train_indices, val_indices, test_indices])
print("All rows covered exactly once:", len(all_indices) == len(timestamps) and len(np.unique(all_indices)) == len(timestamps))
