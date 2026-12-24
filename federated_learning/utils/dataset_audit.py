from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from federated_learning.config import LABEL_COLUMN, SELECTED_FEATURES


def _record_counts(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return frame.groupby(columns, sort=False, dropna=False).size()


def _cross_client_duplicate_summary(
    frame: pd.DataFrame,
    columns: list[str],
    partition_path: Path,
    num_clients: int,
) -> dict[str, int | float]:
    client_frames = []
    with np.load(partition_path, allow_pickle=False) as partitions:
        expected = {f"client_{client_id}" for client_id in range(num_clients)}
        if set(partitions.files) != expected:
            raise ValueError(
                f"Expected client keys {sorted(expected)} in {partition_path}"
            )
        for client_id in range(num_clients):
            indices = partitions[f"client_{client_id}"].astype(np.int64, copy=False)
            client_frame = frame.iloc[indices][columns].copy()
            client_frame["_client_id"] = client_id
            client_frames.append(client_frame)

    assigned = pd.concat(client_frames, ignore_index=True)
    grouped = assigned.groupby(columns, sort=False, dropna=False)["_client_id"].agg(
        ["size", "nunique"]
    )
    cross_client = grouped[grouped["nunique"] > 1]
    cross_client_rows = int(cross_client["size"].sum())
    return {
        "duplicate_content_groups_across_clients": int(len(cross_client)),
        "row_assignments_in_cross_client_duplicate_groups": cross_client_rows,
        "percent_of_client_assignments_in_cross_client_duplicate_groups": (
            100.0 * cross_client_rows / len(assigned) if len(assigned) else 0.0
        ),
    }


def audit_duplicate_data(
    source_csv: str | Path,
    artifact_dir: str | Path,
    num_clients: int = 4,
) -> dict[str, Any]:
    source_csv = Path(source_csv)
    artifact_dir = Path(artifact_dir)
    if not source_csv.is_file():
        raise FileNotFoundError(f"Dataset for duplicate audit not found: {source_csv}")

    frame = pd.read_csv(source_csv)
    record_columns = [*SELECTED_FEATURES, LABEL_COLUMN]
    missing = [column for column in record_columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing audit columns: {missing}")
    records = frame[record_columns]

    with np.load(artifact_dir / "global_split.npz", allow_pickle=False) as split:
        train_indices = split["train_indices"].astype(np.int64, copy=False)
        test_indices = split["test_indices"].astype(np.int64, copy=False)
    if (
        len(np.unique(train_indices)) != len(train_indices)
        or len(np.unique(test_indices)) != len(test_indices)
        or set(train_indices.tolist()) & set(test_indices.tolist())
    ):
        raise ValueError("Global split indices are not unique and disjoint")
    if len(train_indices) + len(test_indices) != len(records):
        raise ValueError("Global split does not cover the source dataset")

    train_counts = _record_counts(records.iloc[train_indices], record_columns)
    test_counts = _record_counts(records.iloc[test_indices], record_columns)
    shared = train_counts.index.intersection(test_counts.index)
    train_matching_rows = (
        int(train_counts.loc[shared].sum()) if len(shared) else 0
    )
    test_matching_rows = int(test_counts.loc[shared].sum()) if len(shared) else 0
    paired_overlap = (
        int(
            np.minimum(
                train_counts.loc[shared].to_numpy(),
                test_counts.loc[shared].to_numpy(),
            ).sum()
        )
        if len(shared)
        else 0
    )

    client_overlap = {}
    for distribution in ("iid", "noniid"):
        client_overlap[distribution] = _cross_client_duplicate_summary(
            records,
            record_columns,
            artifact_dir / f"{distribution}_partitions.npz",
            num_clients,
        )

    test_count = len(test_indices)
    return {
        "source_csv": str(source_csv.resolve()),
        "source_duplicate_rows": int(records.duplicated().sum()),
        "train_test": {
            "distinct_record_contents_in_both_splits": int(len(shared)),
            "training_rows_in_shared_content_groups": train_matching_rows,
            "test_rows_matching_training_content": test_matching_rows,
            "test_percent_matching_training_content": (
                100.0 * test_matching_rows / test_count if test_count else 0.0
            ),
            "one_to_one_duplicate_overlap_pairs": paired_overlap,
            "one_to_one_overlap_percent_of_test": (
                100.0 * paired_overlap / test_count if test_count else 0.0
            ),
        },
        "client_partitions": client_overlap,
    }
