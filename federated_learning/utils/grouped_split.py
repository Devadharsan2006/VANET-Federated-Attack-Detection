import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from federated_learning.config import LABEL_COLUMN, SELECTED_FEATURES


def prepare_group_aware_split(
    features: pd.DataFrame,
    labels: pd.Series,
    random_seed: int = 42,
    n_splits: int = 5,
) -> dict:
    if list(features.columns) != SELECTED_FEATURES:
        raise ValueError("Features must use the configured schema and order")
    if len(features) != len(labels):
        raise ValueError("Features and labels have different lengths")
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")

    record_frame = features.copy()
    record_frame[LABEL_COLUMN] = labels.to_numpy()
    groups = pd.MultiIndex.from_frame(record_frame).factorize(sort=False)[0]
    if len(np.unique(groups)) < n_splits:
        raise ValueError("Not enough unique feature-label groups for the requested split")

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    train_indices, test_indices = next(
        splitter.split(features, labels.to_numpy(), groups)
    )
    train_groups = np.unique(groups[train_indices])
    test_groups = np.unique(groups[test_indices])
    if np.intersect1d(train_groups, test_groups).size:
        raise RuntimeError("An identical feature-label group crossed the split")

    y = labels.to_numpy(dtype=np.int64)
    y_train = y[train_indices]
    y_test = y[test_indices]
    if set(np.unique(y_train)) != {0, 1} or set(np.unique(y_test)) != {0, 1}:
        raise ValueError("Group-aware split must contain both classes in train and test")

    raw_features = features.to_numpy(dtype=np.float64)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(raw_features[train_indices])
    X_test = scaler.transform(raw_features[test_indices])

    return {
        "indices": np.arange(len(features), dtype=np.int64),
        "train_indices": train_indices.astype(np.int64, copy=False),
        "test_indices": test_indices.astype(np.int64, copy=False),
        "train_group_ids": groups[train_indices],
        "test_group_ids": groups[test_indices],
        "unique_group_count": int(len(np.unique(groups))),
        "train_group_count": int(len(train_groups)),
        "test_group_count": int(len(test_groups)),
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "scaler": scaler,
        "test_size": len(test_indices) / len(features),
        "random_seed": random_seed,
        "n_splits": n_splits,
    }
