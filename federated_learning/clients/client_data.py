import json
from pathlib import Path

import numpy as np

from federated_learning.config import (
    PROJECT_ROOT,
    SELECTED_FEATURES,
)


def load_client_partition(
    client_id: int,
    distribution: str,
    artifact_dir: str | Path = "federated_learning/results",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one client's rows, mapping original row IDs to train-array positions."""
    if distribution not in {"iid", "noniid"}:
        raise ValueError("distribution must be 'iid' or 'noniid'")
    if client_id < 0:
        raise ValueError("client_id cannot be negative")

    artifact_dir = Path(artifact_dir)
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    split_path = artifact_dir / "global_split.npz"
    partitions_path = artifact_dir / f"{distribution}_partitions.npz"
    schema_path = artifact_dir / "feature_schema.json"

    for path in (split_path, partitions_path, schema_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required client data artifact not found: {path}")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if schema.get("feature_columns") != SELECTED_FEATURES:
        raise ValueError("Saved feature order does not match the configured schema")

    partition_key = f"client_{client_id}"
    with np.load(split_path, allow_pickle=False) as split:
        train_indices = split["train_indices"].astype(np.int64, copy=False)
        X_train = split["X_train"]
        y_train = split["y_train"]
    with np.load(partitions_path, allow_pickle=False) as partition_file:
        if partition_key not in partition_file.files:
            raise ValueError(f"Partition file has no {partition_key}")
        original_indices = partition_file[partition_key].astype(
            np.int64,
            copy=False,
        )

    if X_train.ndim != 2 or X_train.shape[1] != len(SELECTED_FEATURES):
        raise ValueError("Saved training matrix has an unexpected feature shape")
    if len(X_train) != len(train_indices) or len(y_train) != len(train_indices):
        raise ValueError("Saved train arrays do not align with train_indices")
    if len(original_indices) == 0:
        raise ValueError(f"{partition_key} has no training records")
    if len(np.unique(original_indices)) != len(original_indices):
        raise ValueError(f"{partition_key} contains duplicate training indices")

    train_positions = {
        int(original_index): position
        for position, original_index in enumerate(train_indices)
    }
    unknown_indices = [
        int(index) for index in original_indices if int(index) not in train_positions
    ]
    if unknown_indices:
        raise ValueError(
            f"{partition_key} contains indices outside global training data: "
            f"{unknown_indices[:10]}"
        )

    positions = np.asarray(
        [train_positions[int(index)] for index in original_indices],
        dtype=np.int64,
    )
    return X_train[positions], y_train[positions], original_indices.copy()
