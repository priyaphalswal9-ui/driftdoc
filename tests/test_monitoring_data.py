
import numpy as np
import pandas as pd
import pytest

from src.driftdoc.data.dataset import DatasetArrays
from src.driftdoc.data.splits import SplitIndices
from src.driftdoc.monitoring.data import (
    prepare_reference_batch,
    prepare_monitoring_batch,
    create_daily_windows,
)


def make_dataset():
    n = 6

    timestamps = pd.date_range(
        "2023-11-23",
        periods=n,
        freq="12h",
        tz="UTC",
    )

    metadata = np.column_stack(
        [timestamps.as_unit("ns").asi8 // 1000, np.zeros(n)]
    )

    return DatasetArrays(
        x_num=np.zeros((n, 221), dtype=np.float32),
        x_cat=np.zeros((n, 1), dtype=np.float32),
        x_bin=np.zeros((n, 1), dtype=np.float32),
        x_meta=metadata,
        y=np.arange(n, dtype=np.float32),
    )


def make_split(indices):
    return SplitIndices(
        split_name="synthetic",
        partition="test",
        indices=np.array(indices, dtype=np.int64),
        source_path=None,
    )


def test_reference_batch_shape():
    batch = prepare_reference_batch(
        make_dataset(),
        make_split([0, 1, 2]),
    )

    assert batch.features.shape == (3, 223)
    assert batch.size == 3
    assert batch.targets is None


def test_monitoring_batch_excludes_targets():
    batch = prepare_monitoring_batch(
        make_dataset(),
        make_split([3, 4, 5]),
    )

    assert batch.targets is None
    assert batch.features.shape == (3, 223)


def test_daily_windows_group_correctly():
    batch = prepare_monitoring_batch(
        make_dataset(),
        make_split([0, 1, 2, 3, 4, 5]),
    )

    windows = create_daily_windows(batch)

    assert len(windows) == 3
    assert [window.batch.size for window in windows] == [2, 2, 2]


def test_daily_windows_preserve_all_samples():
    batch = prepare_monitoring_batch(
        make_dataset(),
        make_split([0, 1, 2, 3, 4, 5]),
    )

    windows = create_daily_windows(batch)

    assert sum(window.batch.size for window in windows) == batch.size


def test_empty_indices_rejected():
    with pytest.raises(ValueError, match="empty"):
        prepare_monitoring_batch(
            make_dataset(),
            make_split([]),
        )


def test_out_of_range_indices_rejected():
    with pytest.raises(IndexError, match="exceeds"):
        prepare_monitoring_batch(
            make_dataset(),
            make_split([10]),
        )
