
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "delivery-eta"

x_meta = np.load(DATA_DIR / "x_meta.npy")
timestamps = pd.to_datetime(
    x_meta[:, 0], unit="us", utc=True
)

# Drift event boundary
event_date = pd.Timestamp("2023-11-23", tz="UTC")

# Pre-event and post-event indices
pre_indices = np.where(timestamps < event_date)[0]
post_indices = np.where(timestamps >= event_date)[0]

# Chronological 80:20 split of pre-event data
split_point = int(len(pre_indices) * 0.8)

train_indices = pre_indices[:split_point]
val_indices = pre_indices[split_point:]
test_indices = post_indices

splits = {
    "TRAIN": train_indices,
    "VALIDATION": val_indices,
    "TEST": test_indices,
}

for name, indices in splits.items():
    dates = timestamps[indices]

    print(f"\n{name}")
    print("Samples:", len(indices))
    print("Start:", dates.min())
    print("End:", dates.max())
