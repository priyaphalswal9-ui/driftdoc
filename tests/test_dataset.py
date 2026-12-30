from dataclasses import replace

import numpy as np
import pytest

from src.driftdoc.core.config import load_config
from src.driftdoc.data.dataset import load_dataset


def make_feature_files(directory, rows=10):
    np.save(directory / "x_num.npy", np.ones((rows, 5)))
    np.save(directory / "x_cat.npy", np.ones((rows, 1)))
    np.save(directory / "x_bin.npy", np.ones((rows, 1)))
    np.save(directory / "x_meta.npy", np.ones((rows, 2)))


def test_load_dataset_arrays(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    make_feature_files(tmp_path)
    np.save(tmp_path / "y.npy", np.ones(10))

    result = load_dataset(config)

    assert result.row_count == 10
    assert result.x_num.shape == (10, 5)
    assert result.x_cat.shape == (10, 1)
    assert result.y.shape == (10,)


def test_load_dataset_without_targets(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    make_feature_files(tmp_path)

    result = load_dataset(config, include_targets=False)

    assert result.row_count == 10
    assert result.y is None


def test_target_free_loading_does_not_require_y_file(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    make_feature_files(tmp_path)

    result = load_dataset(config, include_targets=False)

    assert result.y is None
    assert not (tmp_path / "y.npy").exists()


def test_default_loading_requires_targets(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    make_feature_files(tmp_path)

    with pytest.raises(FileNotFoundError, match="y.npy"):
        load_dataset(config)


def test_missing_dataset_files(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    with pytest.raises(FileNotFoundError):
        load_dataset(config)


def test_inconsistent_row_counts(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    make_feature_files(tmp_path, rows=10)
    np.save(tmp_path / "x_cat.npy", np.ones((9, 1)))
    np.save(tmp_path / "y.npy", np.ones(10))

    with pytest.raises(ValueError, match="inconsistent row counts"):
        load_dataset(config)


def test_inconsistent_feature_rows_without_targets(tmp_path):
    config = replace(load_config(), dataset_dir=tmp_path)

    make_feature_files(tmp_path, rows=10)
    np.save(tmp_path / "x_cat.npy", np.ones((9, 1)))

    with pytest.raises(ValueError, match="inconsistent row counts"):
        load_dataset(config, include_targets=False)
