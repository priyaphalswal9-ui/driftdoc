
import numpy as np
import pytest

from src.driftdoc.core.config import load_config
from src.driftdoc.data.splits import load_split_indices


def test_load_existing_random_split():
    config = load_config()

    result = load_split_indices(
        config,
        split_name="random-0",
        partition="test",
    )

    assert result.size == 40000
    assert result.indices.ndim == 1
    assert result.indices.dtype == np.int32
    assert result.split_name == "random-0"
    assert result.partition == "test"


def test_missing_train_split():
    config = load_config()

    with pytest.raises(FileNotFoundError):
        load_split_indices(
            config,
            split_name="__missing_split_test__",
            partition="train",
        )


def test_invalid_partition():
    config = load_config()

    with pytest.raises(ValueError):
        load_split_indices(
            config,
            split_name="default",
            partition="validation",
        )


def test_invalid_split_name():
    config = load_config()

    with pytest.raises(ValueError):
        load_split_indices(
            config,
            split_name="../outside",
            partition="test",
        )
