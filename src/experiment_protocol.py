
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT.parent / "data" / "delivery-eta"

EVENT_DATE = pd.Timestamp("2023-11-23", tz="UTC")


def load_experiment_data():
    x_num = np.load(DATA_DIR / "x_num.npy")
    x_cat = np.load(DATA_DIR / "x_cat.npy")
    x_bin = np.load(DATA_DIR / "x_bin.npy")
    x_meta = np.load(DATA_DIR / "x_meta.npy")
    y = np.load(DATA_DIR / "y.npy")

    timestamps = pd.to_datetime(
        x_meta[:, 0],
        unit="us",
        utc=True,
    )

    return x_num, x_cat, x_bin, timestamps, y


def get_experiment_indices(timestamps):
    pre_mask = timestamps < EVENT_DATE
    test_mask = timestamps >= EVENT_DATE

    pre_indices = np.flatnonzero(pre_mask)
    test_indices = np.flatnonzero(test_mask)

    target_train_size = int(len(pre_indices) * 0.8)

    counts = (
        pd.Series(timestamps[pre_indices])
        .value_counts()
        .sort_index()
    )

    cumulative = counts.cumsum()

    position = np.abs(
        cumulative.to_numpy() - target_train_size
    ).argmin()

    boundary = cumulative.index[position]

    train_indices = np.flatnonzero(
        pre_mask & (timestamps <= boundary)
    )

    val_indices = np.flatnonzero(
        pre_mask & (timestamps > boundary)
    )

    return train_indices, val_indices, test_indices, boundary


def prepare_features(x_num, x_cat, x_bin, indices):
    return np.concatenate(
        [
            x_num[indices],
            x_cat[indices].astype(np.float32),
            x_bin[indices],
        ],
        axis=1,
    )
