
from pathlib import Path

import pytest

from src.driftdoc.core.config import load_config


def test_load_project_config():
    config = load_config()

    assert config.project_name == "driftdoc"
    assert config.project_version == "0.1.0"

    assert config.root_dir.is_dir()
    assert config.dataset_dir.name == "delivery-eta"
    assert config.model_dir.name == "models"
    assert config.report_dir.name == "reports"
    assert config.experiment_dir.name == "experiments"

    assert config.event_date == "2023-11-23"
    assert config.evaluation_metric == "rmse"

    assert config.reference_split == "train"
    assert config.validation_split == "val"
    assert config.post_event_split == "test"


def test_missing_config_file():
    missing_path = Path("this_config_does_not_exist.yaml")

    with pytest.raises(FileNotFoundError):
        load_config(missing_path)
