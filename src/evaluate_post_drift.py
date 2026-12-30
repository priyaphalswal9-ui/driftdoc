
from pathlib import Path

import joblib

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

MODEL_PATH = (
    MODEL_DIR
    / "baseline_hist_gradient_boosting_group_aware.joblib"
)


# 1. Load dataset and model
x_num, x_cat, x_bin, timestamps, y = load_experiment_data()

model = joblib.load(MODEL_PATH)


# 2. Reuse the exact same experiment split
(
    train_indices,
    val_indices,
    test_indices,
    boundary,
) = get_experiment_indices(timestamps)


# 3. Prepare validation and post-drift test features
X_val = prepare_features(
    x_num, x_cat, x_bin, val_indices
)

X_test = prepare_features(
    x_num, x_cat, x_bin, test_indices
)

y_val = y[val_indices]
y_test = y[test_indices]


# 4. Generate predictions
val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)


# 5. Calculate metrics
val_rmse = root_mean_squared_error(
    y_val, val_predictions
)

test_rmse = root_mean_squared_error(
    y_test, test_predictions
)

val_mae = mean_absolute_error(
    y_val, val_predictions
)

test_mae = mean_absolute_error(
    y_test, test_predictions
)

val_mean_residual = (
    y_val - val_predictions
).mean()

test_mean_residual = (
    y_test - test_predictions
).mean()


# 6. Calculate performance degradation
rmse_increase = test_rmse - val_rmse

relative_increase = (
    rmse_increase / val_rmse
) * 100


# 7. Display results
print("\nPOST-DRIFT PERFORMANCE EVALUATION")
print("---------------------------------")

print("Model:", MODEL_PATH.name)
print("Split boundary:", boundary)

print("\nVALIDATION (PRE-DRIFT)")
print("Samples:", len(val_indices))
print("RMSE:", round(val_rmse, 5))
print("MAE:", round(val_mae, 5))
print("Mean residual:", round(val_mean_residual, 5))

print("\nTEST (POST-DRIFT)")
print("Samples:", len(test_indices))
print("RMSE:", round(test_rmse, 5))
print("MAE:", round(test_mae, 5))
print("Mean residual:", round(test_mean_residual, 5))

print("\nDEGRADATION")
print("RMSE increase:", round(rmse_increase, 5))
print("Relative RMSE increase:", round(relative_increase, 2), "%")
