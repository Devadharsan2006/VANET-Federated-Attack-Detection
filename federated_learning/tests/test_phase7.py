import unittest

import numpy as np
import pandas as pd

from federated_learning.config import LABEL_COLUMN, SELECTED_FEATURES
from federated_learning.utils.grouped_split import prepare_group_aware_split


class Phase7GroupSplitTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2027)
        self.features = pd.DataFrame(
            rng.normal(size=(100, len(SELECTED_FEATURES))),
            columns=SELECTED_FEATURES,
        )
        self.labels = pd.Series(
            np.tile(np.array([0, 1], dtype=np.int64), 50),
            name=LABEL_COLUMN,
        )
        self.features = pd.concat(
            [self.features, self.features.iloc[:12]],
            ignore_index=True,
        )
        self.labels = pd.concat(
            [self.labels, self.labels.iloc[:12]],
            ignore_index=True,
        )

    def test_group_contents_do_not_cross_and_scaler_uses_train_only(self):
        split = prepare_group_aware_split(self.features, self.labels, random_seed=42)
        train_frame = self.features.iloc[split["train_indices"]].copy()
        train_frame[LABEL_COLUMN] = split["y_train"]
        test_frame = self.features.iloc[split["test_indices"]].copy()
        test_frame[LABEL_COLUMN] = split["y_test"]
        train_groups = set(pd.MultiIndex.from_frame(train_frame).tolist())
        test_groups = set(pd.MultiIndex.from_frame(test_frame).tolist())
        self.assertFalse(train_groups & test_groups)
        self.assertEqual(len(split["train_indices"]) + len(split["test_indices"]), len(self.features))
        np.testing.assert_allclose(
            split["scaler"].mean_,
            self.features.iloc[split["train_indices"]].to_numpy().mean(axis=0),
            rtol=0,
            atol=1e-10,
        )
        self.assertEqual(set(np.unique(split["y_train"])), {0, 1})
        self.assertEqual(set(np.unique(split["y_test"])), {0, 1})

    def test_group_aware_split_is_reproducible(self):
        first = prepare_group_aware_split(self.features, self.labels, random_seed=42)
        second = prepare_group_aware_split(self.features, self.labels, random_seed=42)
        np.testing.assert_array_equal(first["train_indices"], second["train_indices"])
        np.testing.assert_array_equal(first["test_indices"], second["test_indices"])
        np.testing.assert_array_equal(first["X_train"], second["X_train"])


if __name__ == "__main__":
    unittest.main()
