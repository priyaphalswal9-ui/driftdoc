
from pathlib import Path

import numpy as np
import pandas as pd

from src.driftdoc.core.config import load_config
from src.driftdoc.data.dataset import load_dataset
from src.driftdoc.data.assembly import assemble_features
from src.driftdoc.monitoring.data import (
    MonitoringBatch,
    prepare_reference_batch,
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
from src.run_fault_injection_experiments import build_splits


SEED = 42

OUTPUT_DAILY = Path("reports/stable_fault_injection_daily.csv")
OUTPUT_SUMMARY = Path("reports/stable_fault_injection_summary.csv")


def detection_metrics(truth, alerts):
    truth = np.asarray(truth, dtype=bool)
    alerts = np.asarray(alerts, dtype=bool)

    tp = int(np.sum(truth & alerts))
    fp = int(np.sum(~truth & alerts))
    fn = int(np.sum(truth & ~alerts))
    tn = int(np.sum(~truth & ~alerts))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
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


def main():
    print("=" * 65)
    print("DRIFTDOC STABLE-PERIOD FAULT-INJECTION EXPERIMENTS")
    print("=" * 65)

    if OUTPUT_DAILY.exists() or OUTPUT_SUMMARY.exists():
        raise FileExistsError(
            "Stable experiment output already exists. "
            "Move or rename it before rerunning."
        )

    config = load_config()

    print("\n[1/5] Loading dataset and group-aware splits...")

    dataset = load_dataset(config, include_targets=False)

    reference_split, post_split, validation_indices = build_splits(
        dataset, config
    )

    reference_batch = prepare_reference_batch(
        dataset, reference_split
    )

    validation_features = assemble_features(
        dataset.x_num,
        dataset.x_cat,
        dataset.x_bin,
        validation_indices,
    )

    validation_timestamps = pd.to_datetime(
        dataset.x_meta[validation_indices, 0],
        unit="us",
        utc=True,
    )

    validation_batch = MonitoringBatch(
        timestamps=validation_timestamps,
        features=validation_features,
        targets=None,
    )

    if len(reference_batch.features) != 147523:
        raise ValueError("Unexpected reference split size.")

    if len(validation_batch.features) != 36880:
        raise ValueError("Unexpected validation split size.")

    print("Training reference:", len(reference_batch.features))
    print("Validation monitoring:", len(validation_batch.features))
    print(
        "Validation days:",
        validation_batch.timestamps.normalize().nunique(),
    )

    print("\n[2/5] Loading model and reference statistics...")

    model = load_baseline_model(config)
    indicator_config = IndicatorConfig(random_seed=SEED)

    reference_predictions = predict(
        model, reference_batch.features
    )

    reference_statistics = prepare_reference_statistics(
        reference_batch.features,
        reference_predictions,
        config=indicator_config,
    )

    print("\n[3/5] Defining fault scenarios...")

    scenarios = {
        "clean_control": lambda: clean_control(
            validation_batch.features
        ),
        "missingness": lambda: inject_missingness(
            validation_batch.features,
            feature_indices=(0, 10, 20, 30, 40, 60, 70, 80, 90, 100),
            missing_rate=0.80,
            seed=SEED,
        ),
        "numeric_shift": lambda: inject_numeric_shift(
            validation_batch.features,
            reference_batch.features,
            feature_indices=(0, 10, 150),
            shift_std=1.5,
            affected_row_fraction=1.0,
            seed=SEED,
        ),
        "categorical_shift": lambda: inject_categorical_shift(
            validation_batch.features,
            target_category=0,
            target_proportion=0.10,
            seed=SEED,
        ),
        "combined_fault": lambda: inject_combined_fault(
            validation_batch.features,
            reference_batch.features,
            seed=SEED,
        ),
    }

    daily_records = []
    summary_records = []

    print("\n[4/5] Running stable-period scenarios...")

    for scenario_name, injector in scenarios.items():
        print("\nRunning:", scenario_name)

        result = injector()

        scenario_batch = MonitoringBatch(
            timestamps=validation_batch.timestamps,
            features=result.features,
            targets=None,
        )

        windows = create_daily_windows(scenario_batch)

        scenario_truth = []
        scenario_alerts = []

        affected_cells = int(result.affected_mask.sum())
        affected_rows = int(result.affected_mask.any(axis=1).sum())

        for window in windows:
            day_predictions = predict(
                model, window.batch.features
            )

            indicators = calculate_daily_indicators(
                window.batch.features,
                day_predictions,
                reference_statistics,
                config=indicator_config,
            )

            day_mask = (
                scenario_batch.timestamps.normalize()
                == window.date
            )

            fault_present = bool(
                result.affected_mask[day_mask].any()
            )

            alert = bool(indicators["label_free_alert"])

            daily_records.append({
                "scenario": scenario_name,
                "date": str(window.date),
                "fault_present": fault_present,
                "affected_cells": int(
                    result.affected_mask[day_mask].sum()
                ),
                "affected_rows": int(
                    result.affected_mask[day_mask].any(axis=1).sum()
                ),
                **indicators,
            })

            scenario_truth.append(fault_present)
            scenario_alerts.append(alert)

        metrics = detection_metrics(
            scenario_truth, scenario_alerts
        )

        summary_records.append({
            "scenario": scenario_name,
            "days": len(windows),
            "fault_days": int(sum(scenario_truth)),
            "alert_days": int(sum(scenario_alerts)),
            "affected_cells": affected_cells,
            "affected_rows": affected_rows,
            **metrics,
        })

        print(
            f"Fault days: {sum(scenario_truth)} | "
            f"Alert days: {sum(scenario_alerts)}"
        )

    print("\n[5/5] Saving experiment outputs...")

    daily_df = pd.DataFrame(daily_records)
    summary_df = pd.DataFrame(summary_records)

    OUTPUT_DAILY.parent.mkdir(parents=True, exist_ok=True)

    daily_df.to_csv(OUTPUT_DAILY, index=False)
    summary_df.to_csv(OUTPUT_SUMMARY, index=False)

    print("\nSTABLE FAULT-INJECTION SUMMARY")
    print(summary_df.to_string(index=False))

    print("\nSaved:", OUTPUT_DAILY.resolve())
    print("Saved:", OUTPUT_SUMMARY.resolve())


if __name__ == "__main__":
    main()
