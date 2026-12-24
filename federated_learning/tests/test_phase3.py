import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from federated_learning.config import SELECTED_FEATURES
from federated_learning.utils.data_loader import (
    DataValidationError,
    load_processed_dataset,
    map_binary_labels,
    prepare_global_split,
)
from federated_learning.utils.data_splitter import (
    PartitionError,
    dirichlet_noniid_partition,
    iid_partition,
)


def make_dataset(rows=80, missing=None, infinite=None):
    rng = np.random.default_rng(42)
    data = {}
    for index, column in enumerate(SELECTED_FEATURES):
        data[column] = rng.normal(size=rows) + index
    data["binary_label"] = np.array([0, 1] * (rows // 2))
    if missing:
        data[missing[0]][missing[1]] = np.nan
    if infinite:
        data[infinite[0]][infinite[1]] = np.inf
    data["sender"] = np.arange(rows)
    data["Attack"] = np.where(np.array(data["binary_label"]) == 1, "Attack", "Normal")
    return pd.DataFrame(data)


class DataLoaderTests(unittest.TestCase):
    def test_feature_schema_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            make_dataset().drop(columns=["posx"]).to_csv(path, index=False)
            with self.assertRaises(DataValidationError):
                load_processed_dataset(path)

    def test_missing_values_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            make_dataset(missing=("posx", 3)).to_csv(path, index=False)
            with self.assertRaises(DataValidationError):
                load_processed_dataset(path)

    def test_infinite_values_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dataset.csv"
            make_dataset(infinite=("speed_magnitude", 5)).to_csv(path, index=False)
            with self.assertRaises(DataValidationError):
                load_processed_dataset(path)

    def test_label_mapping(self):
        mapped = map_binary_labels(["Normal", "Attack", "Fault"])
        self.assertEqual(mapped.tolist(), [0, 1, 1])

        binary = map_binary_labels([0, 1, 1, 0])
        self.assertEqual(binary.tolist(), [0, 1, 1, 0])

        with self.assertRaises(DataValidationError):
            map_binary_labels(["Normal", "Unknown"])

    def test_global_split_separation_and_scaler(self):
        df = make_dataset()
        features = df[SELECTED_FEATURES]
        labels = df["binary_label"]
        split = prepare_global_split(features, labels, random_seed=42)

        train = set(split["train_indices"].tolist())
        test = set(split["test_indices"].tolist())
        self.assertFalse(train & test)
        self.assertEqual(train | test, set(range(len(df))))
        self.assertEqual(len(split["X_train"]), len(train))
        self.assertEqual(len(split["X_test"]), len(test))
        self.assertAlmostEqual(float(split["X_train"].mean()), 0.0, places=12)


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, 1] * 40)
        self.indices = np.arange(len(self.y))

    def test_iid_partition_complete_disjoint_reproducible(self):
        first = iid_partition(self.y, self.indices, 4, 42)
        second = iid_partition(self.y, self.indices, 4, 42)

        for client_id in range(4):
            np.testing.assert_array_equal(first[client_id], second[client_id])

        flat = np.concatenate(list(first.values()))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat.tolist()), set(self.indices.tolist()))

    def test_noniid_partition_complete_disjoint_reproducible(self):
        first = dirichlet_noniid_partition(
            self.y,
            self.indices,
            4,
            alpha=0.3,
            random_seed=42,
        )
        second = dirichlet_noniid_partition(
            self.y,
            self.indices,
            4,
            alpha=0.3,
            random_seed=42,
        )

        for client_id in range(4):
            np.testing.assert_array_equal(first[client_id], second[client_id])

        flat = np.concatenate(list(first.values()))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(set(flat.tolist()), set(self.indices.tolist()))

    def test_zero_client_partition_fails_or_retries(self):
        y = np.zeros(4, dtype=np.int64)
        indices = np.arange(4)
        try:
            partition = dirichlet_noniid_partition(
                y,
                indices,
                4,
                alpha=0.001,
                random_seed=7,
                max_retries=3,
            )
            flat = np.concatenate(list(partition.values()))
            self.assertEqual(set(flat.tolist()), set(indices.tolist()))
        except PartitionError as error:
            self.assertIn("deterministic retries", str(error))


if __name__ == "__main__":
    unittest.main()
