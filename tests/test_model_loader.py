
from dataclasses import replace

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from src.driftdoc.core.config import load_config
from src.driftdoc.baseline.loader import load_baseline_model


def test_load_existing_baseline_model():
    config = load_config()

    model = load_baseline_model(config)

    assert callable(model.predict)


def test_missing_model_file(tmp_path):
    config = replace(
        load_config(),
        model_dir=tmp_path,
        baseline_model_file="missing_model.joblib",
    )

    with pytest.raises(FileNotFoundError):
        load_baseline_model(config)


def test_model_without_predict_method(tmp_path):
    config = replace(
        load_config(),
        model_dir=tmp_path,
        baseline_model_file="invalid_model.joblib",
    )

    joblib.dump({"model": "invalid"}, tmp_path / "invalid_model.joblib")

    with pytest.raises(TypeError, match="predict"):
        load_baseline_model(config)


def test_loaded_model_can_predict():
    config = load_config()
    model = load_baseline_model(config)

    predictions = model.predict(np.zeros((5, 223)))

    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()
