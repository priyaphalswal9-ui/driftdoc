
from pathlib import Path
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "delivery-eta"

x_num = np.load(DATA_DIR / "x_num.npy")
x_cat = np.load(DATA_DIR / "x_cat.npy")
x_bin = np.load(DATA_DIR / "x_bin.npy")
y = np.load(DATA_DIR / "y.npy")

print("FEATURE DTYPES")
print("Numerical:", x_num.dtype)
print("Categorical:", x_cat.dtype)
print("Binary:", x_bin.dtype)
print("Target:", y.dtype)

print("\nCATEGORICAL FEATURE")
print("Shape:", x_cat.shape)
print("Unique values:", np.unique(x_cat, return_counts=True))

print("\nBINARY FEATURE")
print("Shape:", x_bin.shape)
print("Unique values:", np.unique(x_bin, return_counts=True))

print("\nNUMERICAL FEATURE CHECK")
print("NaN count:", np.isnan(x_num).sum())
print("Infinite values:", np.isinf(x_num).sum())

print("\nTARGET CHECK")
print("NaN count:", np.isnan(y).sum())
print("Infinite values:", np.isinf(y).sum())
print("Mean:", np.mean(y))
print("Std:", np.std(y))
print("Min:", np.min(y))
print("Max:", np.max(y))
