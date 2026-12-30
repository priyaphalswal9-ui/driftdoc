
from pathlib import Path
from typing import Any

import joblib

from src.driftdoc.core.config import ProjectConfig


def load_baseline_model(config: ProjectConfig) -> Any:
    """
    Load the configured pretrained baseline model.

    The existing model is loaded without retraining or modification.
    """

    model_path = (
        config.model_dir / config.baseline_model_file
    ).resolve()

    if not model_path.is_relative_to(config.model_dir.resolve()):
        raise ValueError("Model path is outside the configured model directory.")

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Baseline model not found: {model_path}"
        )

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load baseline model: {model_path}"
        ) from exc

    if not callable(getattr(model, "predict", None)):
        raise TypeError(
            "Loaded baseline model does not provide a predict() method."
        )

    return model
