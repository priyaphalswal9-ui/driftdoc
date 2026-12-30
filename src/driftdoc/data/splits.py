
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.driftdoc.core.config import ProjectConfig


@dataclass(frozen=True)
class SplitIndices:
    split_name: str
    partition: str
    indices: np.ndarray
    source_path: Path

    @property
    def size(self) -> int:
        return len(self.indices)


def load_split_indices(
    config: ProjectConfig,
    split_name: str,
    partition: str,
) -> SplitIndices:
    """
    Load and validate row indices for a dataset split.

    Example:
        split_name="random-0"
        partition="test"
    """

    if not split_name or Path(split_name).name != split_name:
        raise ValueError("Invalid split name.")

    if partition not in {"train", "val", "test"}:
        raise ValueError(
            "partition must be one of: train, val, test"
        )

    splits_root = (config.dataset_dir / "splits").resolve()
    split_path = (
        splits_root / split_name / f"{partition}.npy"
    ).resolve()

    if not split_path.is_relative_to(splits_root):
        raise ValueError("Split path is outside the splits directory.")

    if not split_path.is_file():
        raise FileNotFoundError(
            f"Split file not found: {split_path}"
        )

    indices = np.load(
        split_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    if indices.ndim != 1:
        raise ValueError("Split indices must be a 1D array.")

    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Split indices must contain integers.")

    if np.any(indices < 0):
        raise ValueError("Split indices cannot be negative.")

    if len(np.unique(indices)) != len(indices):
        raise ValueError("Duplicate indices found in split.")

    return SplitIndices(
        split_name=split_name,
        partition=partition,
        indices=indices,
        source_path=split_path,
    )
