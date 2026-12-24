import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from federated_learning.config import (
    BINARY_LABEL_NAMES,
    DATASET_CONFIG,
    LABEL_COLUMN,
    LABEL_MAPPING,
    PROJECT_ROOT,
    SELECTED_FEATURES,
    SELECTED_FEATURES_PATH,
)


class DataValidationError(ValueError):
    pass


def map_binary_labels(labels: Iterable) -> pd.Series:
    values = pd.Series(list(labels), copy=True)

    if set(values.dropna().unique()).issubset({0, 1, False, True}):
        mapped = values.astype("int64")
    else:
        mapped = values.map(LABEL_MAPPING)

    if mapped.isna().any():
        unknown = sorted(str(value) for value in values[mapped.isna()].unique())
        raise DataValidationError(
            f"Unrecognized labels; no binary mapping exists for: {unknown}"
        )

    unique = set(mapped.unique())
    if not unique.issubset({0, 1}) or unique != {0, 1}:
        raise DataValidationError(
            f"Binary label mapping must contain both 0 and 1; found {sorted(unique)}"
        )
    return mapped


def load_processed_dataset(
    dataset_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    path = Path(dataset_path) if dataset_path is not None else SELECTED_FEATURES_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}. "
            "Run Member 2's preprocessing/feature selection pipeline first."
        )

    df = pd.read_csv(path)

    missing_columns = [
        column for column in [*SELECTED_FEATURES, LABEL_COLUMN]
        if column not in df.columns
    ]
    if missing_columns:
        raise DataValidationError(
            f"Dataset is missing required columns: {missing_columns}"
        )

    features = df[SELECTED_FEATURES].copy()
    non_numeric = [
        column
        for column in SELECTED_FEATURES
        if not pd.api.types.is_numeric_dtype(features[column])
    ]
    if non_numeric:
        raise DataValidationError(
            f"Feature columns must be numeric; invalid columns: {non_numeric}"
        )

    missing_values = features.isna().sum()
    missing_columns = missing_values[missing_values > 0].to_dict()
    if missing_columns:
        raise DataValidationError(
            f"Missing feature values found; no values were silently filled: "
            f"{missing_columns}"
        )

    feature_array = features.to_numpy(dtype=np.float64)
    if not np.isfinite(feature_array).all():
        invalid_columns = [
            column
            for column in SELECTED_FEATURES
            if not np.isfinite(features[column].to_numpy(dtype=np.float64)).all()
        ]
        raise DataValidationError(
            f"Infinite feature values found in: {invalid_columns}"
        )

    labels = map_binary_labels(df[LABEL_COLUMN])
    return features, labels


def prepare_global_split(
    features: pd.DataFrame,
    labels: pd.Series,
    test_size: float = DATASET_CONFIG["test_size"],
    random_seed: int = DATASET_CONFIG["random_seed"],
) -> dict:
    if len(features) != len(labels):
        raise DataValidationError("Features and labels have different lengths")

    indices = np.arange(len(features))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_seed,
        stratify=labels.to_numpy(),
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(features.iloc[train_indices].to_numpy(dtype=np.float64))
    X_test = scaler.transform(features.iloc[test_indices].to_numpy(dtype=np.float64))
    y_train = labels.iloc[train_indices].to_numpy(dtype=np.int64)
    y_test = labels.iloc[test_indices].to_numpy(dtype=np.int64)

    return {
        "indices": indices,
        "train_indices": train_indices,
        "test_indices": test_indices,
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "test_size": test_size,
        "random_seed": random_seed,
    }


def save_phase3_artifacts(
    split: dict,
    iid_partitions: dict[int, np.ndarray],
    non_iid_partitions: dict[int, np.ndarray],
    output_dir: str | Path = "federated_learning/results",
    alpha: float = DATASET_CONFIG["dirichlet_alpha"],
    num_clients: int = DATASET_CONFIG["num_clients"],
    dataset_summary: dict | None = None,
) -> dict:
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(split["scaler"], output_dir / "global_scaler.joblib")

    feature_schema = {
        "feature_columns": SELECTED_FEATURES,
        "label_column": LABEL_COLUMN,
        "label_mapping": LABEL_MAPPING,
        "binary_label_names": BINARY_LABEL_NAMES,
    }
    (output_dir / "feature_schema.json").write_text(
        json.dumps(feature_schema, indent=2),
        encoding="utf-8",
    )
    (output_dir / "label_mapping.json").write_text(
        json.dumps(
            {
                "label_mapping": LABEL_MAPPING,
                "binary_label_names": BINARY_LABEL_NAMES,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    np.savez(
        output_dir / "global_split.npz",
        train_indices=split["train_indices"],
        test_indices=split["test_indices"],
        X_train=split["X_train"],
        y_train=split["y_train"],
        X_test=split["X_test"],
        y_test=split["y_test"],
    )

    distribution = {}
    for name, partitions in (
        ("iid", iid_partitions),
        ("noniid", non_iid_partitions),
    ):
        partition_arrays = {
            f"client_{client_id}": indices
            for client_id, indices in partitions.items()
        }
        np.savez(output_dir / f"{name}_partitions.npz", **partition_arrays)

        distribution[name] = {}
        y_train = split["y_train"]
        train_indices = split["train_indices"]
        for client_id, indices in partitions.items():
            labels = y_train[np.isin(train_indices, indices)]
            full_counts = {
                str(label): int(np.sum(labels == label))
                for label in (0, 1)
            }
            total = int(len(labels))
            distribution[name][str(client_id)] = {
                "sample_count": total,
                "label_counts": full_counts,
                "label_proportions": {
                    str(label): (
                        full_counts[str(label)] / total if total else 0.0
                    )
                    for label in (0, 1)
                },
            }

    split_metadata = {
        "random_seed": split["random_seed"],
        "test_size": split["test_size"],
        "train_samples": int(len(split["train_indices"])),
        "test_samples": int(len(split["test_indices"])),
        "train_index_coverage": len(set(split["train_indices"])),
        "test_index_coverage": len(set(split["test_indices"])),
        "train_test_overlap": len(
            set(split["train_indices"]) & set(split["test_indices"])
        ),
        "global_label_counts": {
            str(int(label)): int(np.sum(split["y_train"] == label))
            for label in np.unique(split["y_train"])
        },
        "scaler_fitted_on": "global_training_data_only",
    }
    (output_dir / "split_metadata.json").write_text(
        json.dumps(split_metadata, indent=2),
        encoding="utf-8",
    )

    partition_metadata = {
        "random_seed": split["random_seed"],
        "num_clients": num_clients,
        "dirichlet_alpha": alpha,
        "iid": distribution["iid"],
        "noniid": distribution["noniid"],
        "test_indices_excluded": True,
    }
    (output_dir / "partition_metadata.json").write_text(
        json.dumps(partition_metadata, indent=2),
        encoding="utf-8",
    )
    if dataset_summary is not None:
        (output_dir / "dataset_summary.json").write_text(
            json.dumps(dataset_summary, indent=2),
            encoding="utf-8",
        )

    return {
        "output_dir": str(output_dir),
        "split_metadata": split_metadata,
        "partition_metadata": partition_metadata,
        "dataset_summary": dataset_summary,
    }
