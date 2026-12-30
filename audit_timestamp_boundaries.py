import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "delivery-eta"

x_meta = np.load(DATA_DIR / "x_meta.npy")
timestamps = pd.to_datetime(x_meta[:, 0], unit="us", utc=True)

event_date = pd.Timestamp("2023-11-23", tz="UTC")

pre = np.where(timestamps < event_date)[0]
post = np.where(timestamps >= event_date)[0]

split_point = int(len(pre) * 0.8)

train = pre[:split_point]
val = pre[split_point:]
test = post

print("===== TRAIN / VALIDATION BOUNDARY =====")

boundary_time = timestamps[train[-1]]

print("Boundary timestamp:", boundary_time)
print("Total rows at boundary:", np.sum(timestamps == boundary_time))
print("Rows in train at boundary:", np.sum(timestamps[train] == boundary_time))
print("Rows in validation at boundary:", np.sum(timestamps[val] == boundary_time))

print("\n===== UNIQUE TIMESTAMP OVERLAP =====")

for name, a, b in [
    ("Train / Validation", train, val),
    ("Train / Test", train, test),
    ("Validation / Test", val, test),
]:
    overlap = np.intersect1d(
        np.unique(timestamps[a]),
        np.unique(timestamps[b])
    )
    print(name, ":", len(overlap))

print("\n===== DUPLICATE TIMESTAMP SUMMARY =====")
counts = pd.Series(timestamps).value_counts()
print("Timestamps occurring more than once:", (counts > 1).sum())
print("Maximum rows at one timestamp:", counts.max())
