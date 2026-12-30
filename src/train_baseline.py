
from pathlib import Path

import joblib

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    root_mean_squared_error,
    mean_absolute_error,
)

from experiment_protocol import (
    load_experiment_data,
    get_experiment_indices,
    prepare_features,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load dataset
x_num, x_cat, x_bin, timestamps, y = load_experiment_data()


# 2. Generate group-aware chronological split
(
    train_indices,
    val_indices,
    test_indices,
    boundary,
) = get_experiment_indices(timestamps)


# 3. Prepare training and validation features
X_train = prepare_features(
    x_num, x_cat, x_bin, train_indices
)

X_val = prepare_features(
    x_num, x_cat, x_bin, val_indices
)

y_train = y[train_indices]
y_val = y[val_indices]


# 4. Display experiment split
print("\nEXPERIMENT SPLIT")
print("----------------")
print("Boundary timestamp:", boundary)
print("Training samples:", len(train_indices))
print("Validation samples:", len(val_indices))
print("Post-drift test samples:", len(test_indices))
print("Total features:", X_train.shape[1])


# 5. Train the original baseline configuration
model = HistGradientBoostingRegressor(
    max_iter=100,
    learning_rate=0.1,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42,
)

print("\nTraining started...")

model.fit(X_train, y_train)


# 6. Evaluate training and validation
train_predictions = model.predict(X_train)
val_predictions = model.predict(X_val)

train_rmse = root_mean_squared_error(
    y_train, train_predictions
)

val_rmse = root_mean_squared_error(
    y_val, val_predictions
)

val_mae = mean_absolute_error(
    y_val, val_predictions
)

val_mean_residual = (
    y_val - val_predictions
).mean()


# 7. Display results
print("\nGROUP-AWARE BASELINE RESULTS")
print("----------------------------")
print("Training RMSE:", round(train_rmse, 5))
print("Validation RMSE:", round(val_rmse, 5))
print("Validation MAE:", round(val_mae, 5))
print(
    "Validation mean residual:",
    round(val_mean_residual, 5),
)


# 8. Save as a separate model
model_path = (
    MODEL_DIR
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)

joblib.dump(model, model_path)

print("\nModel saved at:", model_path)

