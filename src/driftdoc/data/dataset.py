from dataclasses import dataclass

import numpy as np

from src.driftdoc.core.config import ProjectConfig


@dataclass(frozen=True)
class DatasetArrays:
    x_num: np.ndarray
    x_cat: np.ndarray
    x_bin: np.ndarray
    x_meta: np.ndarray
    y: np.ndarray | None = None

    @property
    def row_count(self) -> int:
        return len(self.x_num)


def load_dataset(
    config: ProjectConfig,
    include_targets: bool = True,
) -> DatasetArrays:
    """
    Load dataset arrays using memory mapping.

    Set include_targets=False for label-free monitoring.
    In that mode, y.npy is neither required nor loaded.
    """

    required_files = {
        "x_num": "x_num.npy",
        "x_cat": "x_cat.npy",
        "x_bin": "x_bin.npy",
        "x_meta": "x_meta.npy",
    }

    if include_targets:
        required_files["y"] = "y.npy"

    paths = {
        name: config.dataset_dir / filename
        for name, filename in required_files.items()
    }

    missing = [
        str(path)
        for path in paths.values()
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required dataset files are missing:\n"
            + "\n".join(missing)
        )

    arrays = {
        name: np.load(
            path,
            mmap_mode="r",
            allow_pickle=False,
        )
        for name, path in paths.items()
    }

    for name in ("x_num", "x_cat", "x_bin", "x_meta"):
        if arrays[name].ndim != 2:
            raise ValueError(f"{name} must be a 2D array.")

    if include_targets and arrays["y"].ndim != 1:
        raise ValueError("y must be a 1D array.")

    row_counts = {
        name: len(array)
        for name, array in arrays.items()
    }

    if len(set(row_counts.values())) != 1:
        raise ValueError(
            f"Dataset arrays have inconsistent row counts: {row_counts}"
        )

    return DatasetArrays(**arrays)
