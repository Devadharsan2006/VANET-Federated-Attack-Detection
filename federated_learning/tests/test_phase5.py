"""Phase 5 tests use synthetic data only, not project experiment results."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from federated_learning.config import SELECTED_FEATURES
from federated_learning.models.mlp import VANETMLP
from federated_learning.server.fedavg import aggregate_fedavg
from federated_learning.server.server import run_federated_experiment


class FedAvgTests(unittest.TestCase):
    def test_equal_sample_weight_aggregation(self):
        result = aggregate_fedavg(
            [
                {"weight": np.array([1.0, 3.0], dtype=np.float32)},
                {"weight": np.array([3.0, 5.0], dtype=np.float32)},
            ],
            [4, 4],
        )
        np.testing.assert_allclose(result["weight"], [2.0, 4.0])
        self.assertEqual(result["weight"].dtype, np.float32)

    def test_unequal_sample_weight_aggregation(self):
        result = aggregate_fedavg(
            [
                {"weight": np.array([0.0], dtype=np.float32)},
                {"weight": np.array([4.0], dtype=np.float32)},
            ],
            [1, 3],
        )
        np.testing.assert_allclose(result["weight"], [3.0])

    def test_mapping_names_and_order_are_validated(self):
        first = {"weight": np.array([1.0]), "bias": np.array([0.0])}
        with self.assertRaises(ValueError):
            aggregate_fedavg(
                [first, {"bias": np.array([0.0]), "weight": np.array([1.0])}],
                [1, 1],
            )
        with self.assertRaises(ValueError):
            aggregate_fedavg(
                [first, {"weight": np.array([1.0]), "other": np.array([0.0])}],
                [1, 1],
            )

    def test_parameter_shape_and_dtype_mismatch_are_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_fedavg(
                [
                    {"weight": np.array([1.0, 2.0])},
                    {"weight": np.array([1.0])},
                ],
                [1, 1],
            )
        with self.assertRaises(TypeError):
            aggregate_fedavg(
                [
                    {"weight": np.array([1.0], dtype=np.float32)},
                    {"weight": np.array([1.0], dtype=np.float64)},
                ],
                [1, 1],
            )

    def test_invalid_sample_counts_and_nonfinite_values_are_rejected(self):
        update = {"weight": np.array([1.0], dtype=np.float32)}
        for invalid_count in (0, -1, 1.5, True):
            with self.subTest(count=invalid_count):
                with self.assertRaises((ValueError, TypeError)):
                    aggregate_fedavg([update], [invalid_count])

        with self.assertRaises(ValueError):
            aggregate_fedavg(
                [update, {"weight": np.array([np.inf], dtype=np.float32)}],
                [1, 1],
            )

    def test_integer_buffers_are_preserved_only_when_identical(self):
        result = aggregate_fedavg(
            [
                {
                    "weight": np.array([1.0], dtype=np.float32),
                    "counter": np.array([5], dtype=np.int64),
                },
                {
                    "weight": np.array([3.0], dtype=np.float32),
                    "counter": np.array([5], dtype=np.int64),
                },
            ],
            [1, 1],
        )
        np.testing.assert_array_equal(result["counter"], [5])
        with self.assertRaises(ValueError):
            aggregate_fedavg(
                [
                    {
                        "weight": np.array([1.0], dtype=np.float32),
                        "counter": np.array([5], dtype=np.int64),
                    },
                    {
                        "weight": np.array([3.0], dtype=np.float32),
                        "counter": np.array([6], dtype=np.int64),
                    },
                ],
                [1, 1],
            )


class SyntheticServerArtifacts:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        rng = np.random.default_rng(42)
        self.train_indices = np.arange(1000, 1040, dtype=np.int64)
        self.X_train = rng.normal(
            size=(len(self.train_indices), len(SELECTED_FEATURES))
        ).astype(np.float64)
        self.y_train = np.array([0, 1] * 20, dtype=np.int64)
        self.X_test = rng.normal(size=(8, len(SELECTED_FEATURES))).astype(np.float64)
        self.y_test = np.array([0, 1] * 4, dtype=np.int64)

        np.savez(
            self.directory / "global_split.npz",
            train_indices=self.train_indices,
            test_indices=np.arange(2000, 2008, dtype=np.int64),
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=self.X_test,
            y_test=self.y_test,
        )
        (self.directory / "feature_schema.json").write_text(
            json.dumps({"feature_columns": SELECTED_FEATURES}),
            encoding="utf-8",
        )

        iid_clients = {client_id: [] for client_id in range(4)}
        noniid_clients = {client_id: [] for client_id in range(4)}
        for label in (0, 1):
            label_indices = self.train_indices[self.y_train == label]
            for client_id, records in enumerate(np.array_split(label_indices, 4)):
                iid_clients[client_id].extend(records.tolist())
            class_allocation = (9, 7, 3, 1) if label == 0 else (1, 3, 7, 9)
            offset = 0
            for client_id, count in enumerate(class_allocation):
                noniid_clients[client_id].extend(
                    label_indices[offset:offset + count].tolist()
                )
                offset += count

        partition_statistics = {}
        for distribution, clients in (
            ("iid", iid_clients),
            ("noniid", noniid_clients),
        ):
            partition_statistics[distribution] = {}
            for client_id, records in clients.items():
                labels = [
                    self.y_train[np.flatnonzero(self.train_indices == index)[0]]
                    for index in records
                ]
                label_counts = {
                    str(label): int(np.sum(np.asarray(labels) == label))
                    for label in (0, 1)
                }
                partition_statistics[distribution][str(client_id)] = {
                    "sample_count": len(records),
                    "label_counts": label_counts,
                    "label_proportions": {
                        label: count / len(records)
                        for label, count in label_counts.items()
                    },
                }

        np.savez(
            self.directory / "iid_partitions.npz",
            **{
                f"client_{client_id}": np.asarray(records, dtype=np.int64)
                for client_id, records in iid_clients.items()
            },
        )
        np.savez(
            self.directory / "noniid_partitions.npz",
            **{
                f"client_{client_id}": np.asarray(records, dtype=np.int64)
                for client_id, records in noniid_clients.items()
            },
        )
        (self.directory / "partition_metadata.json").write_text(
            json.dumps(
                {
                    "num_clients": 4,
                    "test_indices_excluded": True,
                    "dirichlet_alpha": 0.3,
                    **partition_statistics,
                }
            ),
            encoding="utf-8",
        )


class FlowerServerTests(unittest.TestCase):
    def test_four_client_multiround_iid_and_noniid_runs_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            artifacts_dir = Path(directory) / "artifacts"
            outputs_dir = Path(directory) / "outputs"
            artifacts_dir.mkdir()
            SyntheticServerArtifacts(str(artifacts_dir))

            results = {}
            for distribution in ("iid", "noniid"):
                results[distribution] = run_federated_experiment(
                    distribution=distribution,
                    artifact_dir=artifacts_dir,
                    output_root=outputs_dir,
                    num_rounds=2,
                    num_clients=4,
                    local_epochs=1,
                    batch_size=4,
                    learning_rate=0.001,
                    random_seed=42,
                    run_id="synthetic-test",
                )

            for distribution, result in results.items():
                run_dir = Path(result["output_dir"])
                self.assertEqual(result["rounds"], 2)
                self.assertTrue((run_dir / "global_model.pt").is_file())
                self.assertTrue((run_dir / "training_config.json").is_file())
                self.assertTrue((run_dir / "round_history.json").is_file())
                self.assertTrue((run_dir / "round_history.csv").is_file())

                history = json.loads(
                    (run_dir / "round_history.json").read_text(encoding="utf-8")
                )
                self.assertEqual(len(history), 2)
                for round_record in history:
                    self.assertEqual(round_record["participating_clients"], 4)
                    self.assertEqual(len(round_record["clients"]), 4)
                    self.assertIsNotNone(round_record["global_evaluation_accuracy"])

                config = json.loads(
                    (run_dir / "training_config.json").read_text(encoding="utf-8")
                )
                self.assertEqual(config["experiment"], distribution)
                self.assertEqual(config["num_clients"], 4)
                self.assertEqual(config["num_rounds"], 2)

                torch.manual_seed(42)
                initial_model = VANETMLP()
                saved_model = torch.load(
                    run_dir / "global_model.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                self.assertTrue(
                    any(
                        not torch.equal(initial, saved_model["state_dict"][name])
                        for name, initial in initial_model.state_dict().items()
                    )
                )

            self.assertNotEqual(
                results["iid"]["output_dir"],
                results["noniid"]["output_dir"],
            )


if __name__ == "__main__":
    unittest.main()
