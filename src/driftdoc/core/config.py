
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    root_dir: Path
    dataset_dir: Path
    model_dir: Path
    report_dir: Path
    experiment_dir: Path

    project_name: str
    project_version: str
    dataset_name: str
    task_type: str
    evaluation_metric: str

    event_date: str
    timezone: str
    group_aware_boundary: str

    baseline_model_file: str
    reference_split: str
    validation_split: str
    post_event_split: str


def load_config(config_path: str | Path | None = None) -> ProjectConfig:
    """
    Load and validate the DriftDoc project configuration.

    Relative paths are resolved from the repository root,
    independently of the current working directory.
    """

    root_dir = Path(__file__).resolve().parents[3]

    if config_path is None:
        config_path = root_dir / "configs" / "project.yaml"
    else:
        config_path = Path(config_path).resolve()

    if not config_path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        raw: dict[str, Any] = yaml.safe_load(file)

    if not isinstance(raw, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    required_sections = [
        "project",
        "paths",
        "dataset",
        "experiment",
        "baseline",
        "monitoring",
    ]

    for section in required_sections:
        if section not in raw or not isinstance(raw[section], dict):
            raise ValueError(
                f"Missing or invalid configuration section: {section}"
            )

    project = raw["project"]
    paths = raw["paths"]
    dataset = raw["dataset"]
    experiment = raw["experiment"]
    baseline = raw["baseline"]
    monitoring = raw["monitoring"]

    required_values = {
        "project.name": project.get("name"),
        "project.version": project.get("version"),
        "paths.dataset_root": paths.get("dataset_root"),
        "paths.model_dir": paths.get("model_dir"),
        "paths.report_dir": paths.get("report_dir"),
        "paths.experiment_dir": paths.get("experiment_dir"),
        "dataset.name": dataset.get("name"),
        "dataset.task_type": dataset.get("task_type"),
        "dataset.evaluation_metric": dataset.get("evaluation_metric"),
        "experiment.event_date": experiment.get("event_date"),
        "experiment.timezone": experiment.get("timezone"),
        "experiment.group_aware_boundary": experiment.get(
            "group_aware_boundary"
        ),
        "baseline.model_file": baseline.get("model_file"),
        "monitoring.reference_split": monitoring.get("reference_split"),
        "monitoring.validation_split": monitoring.get("validation_split"),
        "monitoring.post_event_split": monitoring.get("post_event_split"),
    }

    for key, value in required_values.items():
        if value is None or value == "":
            raise ValueError(f"Missing required configuration value: {key}")

    def resolve_path(value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = root_dir / path
        return path.resolve()

    return ProjectConfig(
        root_dir=root_dir,
        dataset_dir=resolve_path(paths["dataset_root"]),
        model_dir=resolve_path(paths["model_dir"]),
        report_dir=resolve_path(paths["report_dir"]),
        experiment_dir=resolve_path(paths["experiment_dir"]),
        project_name=project["name"],
        project_version=project["version"],
        dataset_name=dataset["name"],
        task_type=dataset["task_type"],
        evaluation_metric=dataset["evaluation_metric"],
        event_date=experiment["event_date"],
        timezone=experiment["timezone"],
        group_aware_boundary=experiment["group_aware_boundary"],
        baseline_model_file=baseline["model_file"],
        reference_split=monitoring["reference_split"],
        validation_split=monitoring["validation_split"],
        post_event_split=monitoring["post_event_split"],
    )
