
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.driftdoc.data.dataset import DatasetArrays
from src.driftdoc.data.splits import SplitIndices
from src.driftdoc.data.assembly import assemble_features, assemble_target


@dataclass(frozen=True)
class MonitoringBatch:
    """A validated batch prepared for model monitoring."""

    timestamps: pd.DatetimeIndex
    features: np.ndarray
    targets: np.ndarray | None

    @property
    def size(self) -> int:
        return len(self.timestamps)


@dataclass(frozen=True)
class DailyMonitoringWindow:
    """Monitoring observations belonging to one UTC calendar day."""

    date: pd.Timestamp
    batch: MonitoringBatch


def _build_batch(
    dataset: DatasetArrays,
    indices: np.ndarray,
    include_targets: bool,
) -> MonitoringBatch:

    if len(indices) == 0:
        raise ValueError("Monitoring indices cannot be empty.")

    if np.any(indices >= dataset.row_count):
        raise IndexError("Monitoring index exceeds dataset size.")

    raw_timestamps = dataset.x_meta[indices, 0]

    timestamps = pd.DatetimeIndex(
        pd.to_datetime(raw_timestamps, unit="us", utc=True)
    )

    if timestamps.isna().any():
        raise ValueError("Timestamps contain missing values.")

    features = assemble_features(
        dataset.x_num,
        dataset.x_cat,
        dataset.x_bin,
        indices,
    )

    targets = (
        assemble_target(dataset.y, indices)
        if include_targets
        else None
    )

    return MonitoringBatch(
        timestamps=timestamps,
        features=features,
        targets=targets,
    )


def prepare_reference_batch(
    dataset: DatasetArrays,
    split: SplitIndices,
) -> MonitoringBatch:
    """Prepare historical reference observations."""

    return _build_batch(
        dataset,
        split.indices,
        include_targets=False,
    )


def prepare_monitoring_batch(
    dataset: DatasetArrays,
    split: SplitIndices,
) -> MonitoringBatch:
    """Prepare incoming observations without exposing target labels."""

    return _build_batch(
        dataset,
        split.indices,
        include_targets=False,
    )


def create_daily_windows(
    batch: MonitoringBatch,
) -> list[DailyMonitoringWindow]:
    """Group monitoring observations by UTC calendar day."""

    if batch.size == 0:
        raise ValueError("Cannot create windows from an empty batch.")

    if batch.timestamps.tz is None:
        raise ValueError("Monitoring timestamps must be timezone-aware.")

    dates = batch.timestamps.normalize()

    windows = []

    for date in dates.unique().sort_values():

        mask = dates == date

        daily_batch = MonitoringBatch(
            timestamps=batch.timestamps[mask],
            features=batch.features[mask],
            targets=None,
        )

        windows.append(
            DailyMonitoringWindow(
                date=date,
                batch=daily_batch,
            )
        )

    return windows
