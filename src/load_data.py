from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT.parent / "data" / "delivery-eta"


def load_dataset():
    x_num = np.load(DATA_DIR / "x_num.npy")
    x_cat = np.load(DATA_DIR / "x_cat.npy")
    x_bin = np.load(DATA_DIR / "x_bin.npy")
    x_meta = np.load(DATA_DIR / "x_meta.npy")
    y = np.load(DATA_DIR / "y.npy")

    timestamps = pd.to_datetime(x_meta[:, 0], unit="us", utc=True)

    return x_num, x_cat, x_bin, timestamps, y


if __name__ == "__main__":
    x_num, x_cat, x_bin, timestamps, y = load_dataset()

    print("Dataset loaded successfully!")
    print("Numerical features:", x_num.shape)
    print("Categorical features:", x_cat.shape)
    print("Binary features:", x_bin.shape)
    print("Target:", y.shape)