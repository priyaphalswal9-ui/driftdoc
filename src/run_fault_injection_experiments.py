
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.driftdoc.core.config import load_config
from src.driftdoc.data.dataset import load_dataset
from src.driftdoc.data.splits import SplitIndices
from src.driftdoc.monitoring.data import (
    MonitoringBatch,
    prepare_reference_batch,
    prepare_monitoring_batch,
    create_daily_windows,
)
from src.driftdoc.monitoring.indicators import (
    IndicatorConfig,
    prepare_reference_statistics,
    calculate_daily_indicators,
)
from src.driftdoc.baseline.loader import load_baseline_model
from src.driftdoc.baseline.predictor import predict
from src.driftdoc.experiments.fault_injection import (
    clean_control,
    inject_missingness,
    inject_numeric_shift,
    inject_categorical_shift,
    inject_combined_fault,
)


SEED = 42


def calculate_detection_metrics(
    ground_truth: np.ndarray,
    alerts: np.ndarray,
) -> dict:
    """Calculate daily fault-detection metrics."""

    ground_truth = np.asarray(ground_truth, dtype=bool)
    alerts = np.asarray(alerts, dtype=bool)

    if ground_truth.shape != alerts.shape:
        raise ValueError(
            "Ground truth and alert arrays must have equal shapes."
        )

    tp = int(np.sum(ground_truth & alerts))
    fp = int(np.sum(~ground_truth & alerts))
    fn = int(np.sum(ground_truth & ~alerts))
    tn = int(np.sum(~ground_truth & ~alerts))

    precision = (
        tp / (tp + fp)
        if tp + fp
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp
        else float("nan")
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
    }


def calculate_performance(
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict:
    """Calculate offline regression performance."""

    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)

    if targets.shape != predictions.shape:
        raise ValueError(
            "Target and prediction arrays must have equal shapes."
        )

    if not np.isfinite(targets).all():
        raise ValueError("Targets contain non-finite values.")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain non-finite values.")

    return {
        "rmse": float(
            np.sqrt(mean_squared_error(targets, predictions))
        ),
        "mae": float(
            mean_absolute_error(targets, predictions)
        ),
    }


def build_splits(
    dataset,
    config,
):
    """Reconstruct the validated custom group-aware split."""

    timestamps = pd.DatetimeIndex(
        pd.to_datetime(
            dataset.x_meta[:, 0],
            unit="us",
            utc=True,
        )
    )

    event_date = pd.Timestamp(config.event_date)

    if event_date.tzinfo is None:
        event_date = event_date.tz_localize("UTC")
    else:
        event_date = event_date.tz_convert("UTC")

    boundary = pd.Timestamp(config.group_aware_boundary)

    if boundary.tzinfo is None:
        boundary = boundary.tz_localize("UTC")
    else:
        boundary = boundary.tz_convert("UTC")

    pre_event_mask = timestamps < event_date

    train_indices = np.flatnonzero(
        pre_event_mask & (timestamps <= boundary)
    )

    val_indices = np.flatnonzero(
        pre_event_mask & (timestamps > boundary)
    )

    post_indices = np.flatnonzero(
        timestamps >= event_date
    )

    if not len(train_indices):
        raise ValueError("Training reference split is empty.")

    if not len(post_indices):
        raise ValueError("Post-event monitoring split is empty.")

    if np.intersect1d(
        train_indices,
        post_indices,
    ).size:
        raise ValueError("Train and post-event splits overlap.")

    train_split = SplitIndices(
        split_name="custom_group_aware",
        partition="train",
        indices=train_indices,
        source_path=Path("custom_group_aware"),
    )

    post_split = SplitIndices(
        split_name="custom_group_aware",
        partition="test",
        indices=post_indices,
        source_path=Path("custom_group_aware"),
    )

    return train_split, post_split, val_indices


def run_scenario(
    scenario_name: str,
    injection_function,
    post_batch: MonitoringBatch,
    model,
    reference_statistics,
    indicator_config,
):
    """Run one intervention through the label-free monitoring pipeline."""

    result = injection_function()

    if result.features.shape != post_batch.features.shape:
        raise ValueError(
            f"{scenario_name}: injected feature shape changed."
        )

    injected_batch = MonitoringBatch(
        timestamps=post_batch.timestamps,
        features=result.features,
        targets=None,
    )

    windows = create_daily_windows(injected_batch)

    daily_records = []

    for window in windows:

        daily_predictions = predict(
            model,
            window.batch.features,
        )

        indicators = calculate_daily_indicators(
            window.batch.features,
            daily_predictions,
            reference_statistics,
            config=indicator_config,
        )

        date_mask = (
            post_batch.timestamps.normalize() == window.date
        )

        daily_fault_mask = result.affected_mask[date_mask]

        fault_present = bool(
            daily_fault_mask.any()
        )

        record = {
            "scenario": scenario_name,
            "date": window.date,
            "fault_present": fault_present,
            "affected_cells": int(
                daily_fault_mask.sum()
            ),
            "affected_rows": int(
                daily_fault_mask.any(axis=1).sum()
            ),
        }

        record.update(indicators)
        daily_records.append(record)

    # Predict in original post-event row order.
    # This keeps predictions aligned with y[post_indices].
    full_predictions = predict(
        model,
        result.features,
    )

    return result, daily_records, full_predictions


def main():
    config = load_config()

    print("=" * 65)
    print("DRIFTDOC CONTROLLED FAULT-INJECTION EXPERIMENTS")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. Load features without target labels.
    # ---------------------------------------------------------

    print("\n[1/6] Loading dataset without targets...")

    dataset = load_dataset(
        config,
        include_targets=False,
    )

    train_split, post_split, val_indices = build_splits(
        dataset,
        config,
    )

    print(
        f"Training reference: {train_split.size:,}\n"
        f"Validation: {len(val_indices):,}\n"
        f"Post-event monitoring: {post_split.size:,}"
    )

    # ---------------------------------------------------------
    # 2. Load baseline model and prepare reference statistics.
    # ---------------------------------------------------------

    print("\n[2/6] Loading baseline model...")

    model = load_baseline_model(config)

    reference_batch = prepare_reference_batch(
        dataset,
        train_split,
    )

    reference_predictions = predict(
        model,
        reference_batch.features,
    )

    indicator_config = IndicatorConfig(
        random_seed=SEED,
    )

    reference_statistics = prepare_reference_statistics(
        reference_batch.features,
        reference_predictions,
        config=indicator_config,
    )

    # ---------------------------------------------------------
    # 3. Prepare post-event monitoring data.
    # ---------------------------------------------------------

    print("\n[3/6] Preparing post-event monitoring batch...")

    post_batch = prepare_monitoring_batch(
        dataset,
        post_split,
    )

    # ---------------------------------------------------------
    # 4. Define controlled scenarios.
    # ---------------------------------------------------------

    print("\n[4/6] Defining fault scenarios...")

    reference_features = reference_batch.features

    scenarios = {
        "clean_control": lambda: clean_control(
            post_batch.features
        ),

        "missingness": lambda: inject_missingness(
            post_batch.features,
            feature_indices=(
                0, 10, 20, 30, 40,
                60, 70, 80, 90, 100,
            ),
            missing_rate=0.80,
            seed=SEED,
        ),

        "numeric_shift": lambda: inject_numeric_shift(
            post_batch.features,
            reference_features=reference_features,
            feature_indices=(0, 10, 150),
            shift_std=1.5,
            affected_row_fraction=1.0,
            seed=SEED,
        ),

        "categorical_shift": lambda: inject_categorical_shift(
            post_batch.features,
            target_category=0,
            target_proportion=0.10,
            seed=SEED,
        ),

        "combined_fault": lambda: inject_combined_fault(
            post_batch.features,
            reference_features=reference_features,
            seed=SEED,
        ),
    }

    # ---------------------------------------------------------
    # 5. Run label-free monitoring.
    # ---------------------------------------------------------

    print("\n[5/6] Running label-free fault-injection experiments...")

    daily_records = []
    summary_records = []
    performance_predictions = {}

    for scenario_name, injection_function in scenarios.items():

        print(f"\nRunning: {scenario_name}")

        result, records, predictions = run_scenario(
            scenario_name=scenario_name,
            injection_function=injection_function,
            post_batch=post_batch,
            model=model,
            reference_statistics=reference_statistics,
            indicator_config=indicator_config,
        )

        daily_records.extend(records)

        performance_predictions[scenario_name] = predictions

        alerts = np.asarray(
            [
                bool(record["label_free_alert"])
                for record in records
            ],
            dtype=bool,
        )

        ground_truth = np.asarray(
            [
                bool(record["fault_present"])
                for record in records
            ],
            dtype=bool,
        )

        detection = calculate_detection_metrics(
            ground_truth,
            alerts,
        )

        summary_records.append({
            "scenario": scenario_name,
            "days": len(records),
            "fault_days": int(ground_truth.sum()),
            "alert_days": int(alerts.sum()),
            "daily_alert_rate": float(alerts.mean()),
            "affected_cells": int(
                result.affected_mask.sum()
            ),
            "affected_rows": int(
                result.affected_mask.any(axis=1).sum()
            ),
            **detection,
        })

        print(
            f"Fault cells: {result.affected_mask.sum():,} | "
            f"Fault days: {ground_truth.sum()} | "
            f"Alert days: {alerts.sum()}"
        )

    # ---------------------------------------------------------
    # 6. Offline evaluation using target labels.
    # ---------------------------------------------------------

    print("\n[6/6] Starting separate offline performance evaluation...")

    # Targets are loaded only after label-free monitoring has finished.
    target_path = config.dataset_dir / "y.npy"

    targets = np.load(
        target_path,
        mmap_mode="r",
        allow_pickle=False,
    )[post_split.indices]

    clean_metrics = calculate_performance(
        targets,
        performance_predictions["clean_control"],
    )

    for record in summary_records:

        scenario_name = record["scenario"]

        predictions = performance_predictions[
            scenario_name
        ]

        metrics = calculate_performance(
            targets,
            predictions,
        )

        record.update({
            "clean_control_rmse": clean_metrics["rmse"],
            "clean_control_mae": clean_metrics["mae"],
            "rmse": metrics["rmse"],
            "mae": metrics["mae"],
            "rmse_change_vs_clean": (
                metrics["rmse"] - clean_metrics["rmse"]
            ),
            "mae_change_vs_clean": (
                metrics["mae"] - clean_metrics["mae"]
            ),
        })

    daily_df = pd.DataFrame(daily_records)
    summary_df = pd.DataFrame(summary_records)

    # ---------------------------------------------------------
    # Save results without overwriting previous evidence.
    # ---------------------------------------------------------

    config.report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    daily_path = (
        config.report_dir
        / "fault_injection_daily_results.csv"
    )

    summary_path = (
        config.report_dir
        / "fault_injection_summary.csv"
    )

    if daily_path.exists() or summary_path.exists():
        raise FileExistsError(
            "Fault-injection output already exists. "
            "Do not overwrite existing research evidence."
        )

    daily_df.to_csv(
        daily_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 65)
    print("FAULT-INJECTION EXPERIMENT SUMMARY")
    print("=" * 65)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved outputs:")
    print(daily_path)
    print(summary_path)


if __name__ == "__main__":
    main()
