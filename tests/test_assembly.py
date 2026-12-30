
import numpy as np
import pytest

from src.driftdoc.data.assembly import (
    assemble_features,
    assemble_target,
)


def test_feature_order_and_shape():
    x_num = np.ones((5, 221), dtype=np.float32)
    x_cat = np.full((5, 1), 2, dtype=np.int64)
    x_bin = np.full((5, 1), 3, dtype=np.float32)

    indices = np.array([0, 2, 4])

    X = assemble_features(x_num, x_cat, x_bin, indices)

    assert X.shape == (3, 223)
    assert np.all(X[:, :221] == 1)
    assert np.all(X[:, 221] == 2)
    assert np.all(X[:, 222] == 3)
    assert X[:, 221].dtype == np.float32


def test_feature_selection_preserves_row_order():
    x_num = np.zeros((4, 221), dtype=np.float32)
    x_num[:, 0] = [10, 20, 30, 40]

    x_cat = np.zeros((4, 1), dtype=np.int64)
    x_bin = np.zeros((4, 1), dtype=np.float32)

    X = assemble_features(
        x_num, x_cat, x_bin, np.array([3, 1])
    )

    assert X[:, 0].tolist() == [40, 20]


def test_rejects_invalid_feature_dimensions():
    with pytest.raises(ValueError, match="221 numerical"):
        assemble_features(
            np.zeros((5, 10)),
            np.zeros((5, 1)),
            np.zeros((5, 1)),
            np.array([0, 1]),
        )


def test_rejects_inconsistent_row_counts():
    with pytest.raises(ValueError, match="same row count"):
        assemble_features(
            np.zeros((5, 221)),
            np.zeros((4, 1)),
            np.zeros((5, 1)),
            np.array([0, 1]),
        )


def test_rejects_out_of_range_indices():
    with pytest.raises(IndexError):
        assemble_features(
            np.zeros((5, 221)),
            np.zeros((5, 1)),
            np.zeros((5, 1)),
            np.array([5]),
        )


def test_target_assembly():
    y = np.array([1.0, 2.0, 3.0, 4.0])

    selected = assemble_target(y, np.array([3, 1]))

    assert selected.tolist() == [4.0, 2.0]


def test_rejects_non_integer_indices():
    with pytest.raises(TypeError):
        assemble_target(
            np.array([1.0, 2.0]),
            np.array([0.5]),
        )
