import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from federated_learning.config import LABEL_COLUMN, SELECTED_FEATURES
from federated_learning.utils.dataset_audit import audit_duplicate_data
from federated_learning.utils.evaluation import binary_classification_metrics


class Phase6EvaluationTests(unittest.TestCase):
    def test_binary_metrics_and_confusion_matrix(self):
        metrics = binary_classification_metrics(
            np.array([0, 0, 1, 1]),
            np.array([0, 1, 0, 1]),
        )
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual((metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"]), (1, 1, 1, 1))
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["precision"], 0.5)
        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["f1_score"], 0.5)
        self.assertEqual(metrics["fpr"], 0.5)
        self.assertEqual(metrics["fnr"], 0.5)

    def test_zero_denominators_are_reported_as_zero(self):
        no_positive_predictions = binary_classification_metrics(
            np.array([1, 1]),
            np.array([0, 0]),
        )
        self.assertEqual(no_positive_predictions["precision"], 0.0)
        self.assertEqual(no_positive_predictions["fpr"], 0.0)
        self.assertEqual(no_positive_predictions["fnr"], 1.0)

        no_positive_labels = binary_classification_metrics(
            np.array([0, 0]),
            np.array([0, 0]),
        )
        self.assertEqual(no_positive_labels["recall"], 0.0)
        self.assertEqual(no_positive_labels["fnr"], 0.0)

    def test_duplicate_audit_detects_split_and_client_overlap(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data = np.arange(10 * len(SELECTED_FEATURES), dtype=np.float64).reshape(
                10,
                len(SELECTED_FEATURES),
            )
            data[4] = data[0]
            data[8] = data[0]
            labels = np.arange(10, dtype=np.int64) % 2
            labels[4] = labels[0]
            labels[8] = labels[0]
            frame = pd.DataFrame(data, columns=SELECTED_FEATURES)
            frame[LABEL_COLUMN] = labels
            source_csv = root / "processed.csv"
            frame.to_csv(source_csv, index=False)

            np.savez(
                root / "global_split.npz",
                train_indices=np.arange(8, dtype=np.int64),
                test_indices=np.array([8, 9], dtype=np.int64),
            )
            clients = {
                "client_0": np.array([0, 1]),
                "client_1": np.array([4, 5]),
                "client_2": np.array([2, 3]),
                "client_3": np.array([6, 7]),
            }
            np.savez(root / "iid_partitions.npz", **clients)
            np.savez(root / "noniid_partitions.npz", **clients)

            audit = audit_duplicate_data(source_csv, root)
            self.assertEqual(audit["source_duplicate_rows"], 2)
            self.assertEqual(
                audit["train_test"]["distinct_record_contents_in_both_splits"],
                1,
            )
            self.assertEqual(
                audit["train_test"]["test_rows_matching_training_content"],
                1,
            )
            self.assertEqual(
                audit["client_partitions"]["iid"][
                    "duplicate_content_groups_across_clients"
                ],
                1,
            )
            self.assertEqual(
                audit["client_partitions"]["noniid"][
                    "duplicate_content_groups_across_clients"
                ],
                1,
            )

    def test_invalid_binary_values_are_rejected(self):
        with self.assertRaises(ValueError):
            binary_classification_metrics(np.array([0, 2]), np.array([0, 1]))


if __name__ == "__main__":
    unittest.main()
