
import numpy as np
import pytest

from src.driftdoc.experiments.fault_injection import (
    clean_control,
    inject_missingness,
    inject_numeric_shift,
    inject_categorical_shift,
    inject_combined_fault,
)


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(100)

    reference = rng.normal(size=(500, 223))
    monitoring = rng.normal(size=(200, 223))

    # Valid categorical and binary columns.
    reference[:, 221] = rng.choice(
        [0, 1], size=500, p=[0.02, 0.98]
    )
    monitoring[:, 221] = rng.choice(
        [0, 1], size=200, p=[0.02, 0.98]
    )
    reference[:, 222] = rng.integers(0, 2, size=500)
    monitoring[:, 222] = rng.integers(0, 2, size=200)

    return reference, monitoring


def test_clean_control_does_not_change_features(sample_data):
    _, X = sample_data
    result = clean_control(X)

    np.testing.assert_array_equal(result.features, X)
    assert not result.affected_mask.any()
    assert result.metadata["injected"] is False


def test_missingness_is_reproducible_and_does_not_mutate_input(sample_data):
    _, X = sample_data
    original = X.copy()

    first = inject_missingness(X, seed=42)
    second = inject_missingness(X, seed=42)

    np.testing.assert_array_equal(first.features, second.features)
    np.testing.assert_array_equal(
        first.affected_mask, second.affected_mask
    )
    np.testing.assert_array_equal(X, original)

    assert first.affected_mask.any()
    assert np.isnan(first.features[first.affected_mask]).all()


def test_numeric_shift_uses_reference_and_preserves_other_columns(sample_data):
    reference, X = sample_data
    original = X.copy()

    result = inject_numeric_shift(
        X,
        reference,
        feature_indices=(0, 10),
        shift_std=1.5,
        seed=42,
    )

    np.testing.assert_array_equal(X, original)

    assert result.affected_mask[:, 0].any()
    assert result.affected_mask[:, 10].any()
    assert not result.affected_mask[:, 221:].any()

    for index in (0, 10):
        difference = (
            result.features[:, index] - X[:, index]
        )
        changed = result.affected_mask[:, index]

        expected = (
            1.5 * np.std(reference[:, index], ddof=1)
        )

        np.testing.assert_allclose(
            difference[changed],
            expected,
        )


def test_categorical_shift_reaches_target_proportion(sample_data):
    _, X = sample_data

    result = inject_categorical_shift(
        X,
        target_category=0,
        target_proportion=0.10,
        seed=42,
    )

    final_proportion = np.mean(
        result.features[:, 221] == 0
    )

    assert final_proportion >= 0.10
    assert final_proportion < 0.105
    assert np.isin(result.features[:, 221], [0, 1]).all()
    assert result.affected_mask[:, 221].any()
    assert not result.affected_mask[:, :221].any()
    assert not result.affected_mask[:, 222].any()


def test_combined_fault_records_all_components(sample_data):
    reference, X = sample_data

    result = inject_combined_fault(
        X,
        reference,
        seed=42,
    )

    assert result.scenario == "combined_fault"
    assert result.affected_mask.any()

    components = result.metadata["components"]

    assert components["missingness"]["affected_cells"] > 0
    assert components["numeric_shift"]["affected_cells"] > 0
    assert components["categorical_shift"]["affected_cells"] > 0

    assert np.isfinite(
        result.features[:, 221:]
    ).all()


def test_invalid_missingness_rate_raises(sample_data):
    _, X = sample_data

    with pytest.raises(ValueError):
        inject_missingness(X, missing_rate=0)


def test_invalid_numeric_feature_index_raises(sample_data):
    reference, X = sample_data

    with pytest.raises(ValueError):
        inject_numeric_shift(
            X,
            reference,
            feature_indices=(221,),
        )


def test_categorical_shift_rejects_invalid_target(sample_data):
    _, X = sample_data

    with pytest.raises(ValueError):
        inject_categorical_shift(X, target_category=2)


def test_injection_does_not_modify_original_data(sample_data):
    reference, X = sample_data
    original = X.copy()
    reference_original = reference.copy()

    inject_combined_fault(X, reference, seed=42)

    np.testing.assert_array_equal(X, original)
    np.testing.assert_array_equal(reference, reference_original)
