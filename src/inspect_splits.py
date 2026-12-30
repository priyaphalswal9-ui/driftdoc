
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "delivery-eta"
SPLIT_DIR = DATA_DIR / "splits"

timestamps = np.load(DATA_DIR / "x_meta.npy")[:, 0]

folders = [
    "default",
    "random-0",
    "random-1",
    "random-2",
    "sliding-window-0",
    "sliding-window-1",
    "sliding-window-2",
]

for folder in folders:
    print(f"\n{'=' * 55}")
    print(folder)

    for split in ["train", "val", "test"]:
        indices = np.load(SPLIT_DIR / folder / f"{split}.npy")

        dates = pd.to_datetime(
            timestamps[indices], unit="us", utc=True
        )

        print(f"\n{split.upper()}")
        print("Rows:", len(indices))
        print("Date range:", dates.min(), "to", dates.max())
        print("Chronological:", dates.is_monotonic_increasing)
