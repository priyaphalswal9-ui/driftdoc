import numpy as np
import pytest
from sklearn.dummy import DummyRegressor

from src.driftdoc.baseline.predictor import predict


def make_model():
    model = DummyRegressor(strategy="mean")
    model.fit(np.zeros((5, 223)), np.array([1, 2, 3, 4, 5]))
    return model


class NaNAwareModel:

    def predict(self, X):
        return np.zeros(len(X))


def test_predict_returns_correct_shape():
    model = make_model()
    X = np.zeros((4, 223))

    predictions = predict(model, X)

    assert predictions.shape == (4,)
    assert np.isfinite(predictions).all()


def test_rejects_wrong_feature_count():
    with pytest.raises(ValueError, match="223"):
        predict(make_model(), np.zeros((4, 10)))


def test_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one"):
        predict(make_model(), np.zeros((0, 223)))


def test_allows_nan_values():
    X = np.zeros((4, 223))
    X[0, 0] = np.nan

    predictions = predict(NaNAwareModel(), X)

    assert predictions.shape == (4,)
    assert np.isfinite(predictions).all()


def test_rejects_infinite_values():
    X = np.zeros((4, 223))
    X[0, 0] = np.inf

    with pytest.raises(ValueError, match="infinite"):
        predict(make_model(), X)


def test_rejects_negative_infinite_values():
    X = np.zeros((4, 223))
    X[0, 0] = -np.inf

    with pytest.raises(ValueError, match="infinite"):
        predict(make_model(), X)


def test_rejects_invalid_model():
    with pytest.raises(TypeError, match="predict"):
        predict({}, np.zeros((4, 223)))
