from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "delivery-eta"

x_num = np.load(DATA_DIR / "x_num.npy")
x_cat = np.load(DATA_DIR / "x_cat.npy")
x_bin = np.load(DATA_DIR / "x_bin.npy")
x_meta = np.load(DATA_DIR / "x_meta.npy")
y = np.load(DATA_DIR / "y.npy")

timestamps = pd.to_datetime(x_meta[:, 0], unit="us", utc=True)
event_date = pd.Timestamp("2023-11-23", tz="UTC")

pre = timestamps < event_date
post = timestamps >= event_date

pre_indices = np.where(pre)[0]
test_indices = np.where(post)[0]

# Original row-based split
split_point = int(len(pre_indices) * 0.8)
old_train = pre_indices[:split_point]
old_val = pre_indices[split_point:]

# Corrected timestamp-group-aware split
counts = timestamps[pre_indices].value_counts().sort_index()
cumulative = counts.cumsum()
position = np.abs(cumulative.values - split_point).argmin()
boundary = cumulative.index[position]

new_train = np.where(pre & (timestamps <= boundary))[0]
new_val = np.where(pre & (timestamps > boundary))[0]

def prepare(indices):
    return np.concatenate([
        x_num[indices],
        x_cat[indices].astype(np.float32),
        x_bin[indices]
    ], axis=1)

def evaluate(name, train_indices, val_indices):
    model = HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.1,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    X_train = prepare(train_indices)
    X_val = prepare(val_indices)

    model.fit(X_train, y[train_indices])

    predictions = model.predict(X_val)

    rmse = root_mean_squared_error(y[val_indices], predictions)

    print(f"\n{name}")
    print("Train samples:", len(train_indices))
    print("Validation samples:", len(val_indices))
    print("Validation RMSE:", round(rmse, 6))

    return model, rmse

print("===== SPLIT SENSITIVITY EXPERIMENT =====")

old_model, old_rmse = evaluate(
    "ORIGINAL SPLIT", old_train, old_val
)

new_model, new_rmse = evaluate(
    "GROUP-AWARE SPLIT", new_train, new_val
)

print("\n===== COMPARISON =====")
print("Original RMSE:", round(old_rmse, 6))
print("Corrected RMSE:", round(new_rmse, 6))
print("Difference:", round(new_rmse - old_rmse, 6))
