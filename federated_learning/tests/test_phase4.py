"""Phase 4 tests use synthetic fixtures only, not project dataset results."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from flwr.client import Client, NumPyClient

from federated_learning.clients.client import VANETFlowerClient
from federated_learning.clients.client_data import load_client_partition
from federated_learning.clients.local_training import train_local_model
from federated_learning.config import SELECTED_FEATURES
from federated_learning.models.mlp import MLPConfig, VANETMLP
from federated_learning.utils.model_parameters import (
    get_model_parameters,
    set_model_parameters,
)


class SyntheticArtifactFixture:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.train_indices = np.random.default_rng(7).permutation(
            np.arange(100, 132, dtype=np.int64)
        )
        self.X_train = np.repeat(
            self.train_indices[:, None].astype(np.float32),
            len(SELECTED_FEATURES),
            axis=1,
        )
        self.y_train = (self.train_indices % 2).astype(np.int64)
        self.test_indices = np.array([900, 901], dtype=np.int64)
        self.client_partitions = {
            client_id: self.train_indices[client_id::4]
            for client_id in range(4)
        }

        np.savez(
            self.directory / "global_split.npz",
            train_indices=self.train_indices,
            test_indices=self.test_indices,
            X_train=self.X_train,
            y_train=self.y_train,
            X_test=np.full((2, len(SELECTED_FEATURES)), -999, dtype=np.float32),
            y_test=np.array([0, 1], dtype=np.int64),
        )
        for distribution in ("iid", "noniid"):
            np.savez(
                self.directory / f"{distribution}_partitions.npz",
                **{
                    f"client_{client_id}": indices
                    for client_id, indices in self.client_partitions.items()
                },
            )
        (self.directory / "feature_schema.json").write_text(
            json.dumps({"feature_columns": SELECTED_FEATURES}),
            encoding="utf-8",
        )


class MLPTests(unittest.TestCase):
    def test_model_initialization_and_input_dimension(self):
        config = MLPConfig(input_dim=11, hidden_dims=(16, 8), dropout=0.0)
        model = VANETMLP(config)
        output = model(torch.zeros((5, 11), dtype=torch.float32))
        self.assertEqual(tuple(output.shape), (5,))
        self.assertEqual(config.input_dim, len(SELECTED_FEATURES))

        configurable_model = VANETMLP(
            MLPConfig(input_dim=7, hidden_dims=(4,), dropout=0.0)
        )
        self.assertEqual(
            tuple(configurable_model(torch.zeros((2, 7))).shape),
            (2,),
        )

    def test_parameter_shapes_match_between_clients(self):
        first = VANETMLP()
        second = VANETMLP()
        self.assertEqual(
            [tuple(value.shape) for value in first.state_dict().values()],
            [tuple(value.shape) for value in second.state_dict().values()],
        )

    def test_parameter_round_trip_preserves_model(self):
        source = VANETMLP()
        target = VANETMLP()
        parameters = get_model_parameters(source)
        set_model_parameters(target, parameters)
        for expected, actual in zip(source.state_dict().values(), target.state_dict().values()):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_parameter_validation_rejects_bad_count_shape_dtype_and_nan(self):
        model = VANETMLP()
        parameters = get_model_parameters(model)

        with self.assertRaises(ValueError):
            set_model_parameters(model, parameters[:-1])

        wrong_shape = [value.copy() for value in parameters]
        wrong_shape[0] = wrong_shape[0].reshape(-1)
        with self.assertRaises(ValueError):
            set_model_parameters(model, wrong_shape)

        wrong_dtype = [value.copy() for value in parameters]
        wrong_dtype[0] = wrong_dtype[0].astype(np.int64)
        with self.assertRaises(TypeError):
            set_model_parameters(model, wrong_dtype)

        non_finite = [value.copy() for value in parameters]
        non_finite[0].flat[0] = np.nan
        with self.assertRaises(ValueError):
            set_model_parameters(model, non_finite)

    def test_local_training_returns_finite_metrics_and_parameters(self):
        rng = np.random.default_rng(42)
        features = rng.normal(size=(24, len(SELECTED_FEATURES))).astype(np.float32)
        labels = np.array([0, 1] * 12, dtype=np.int64)
        model = VANETMLP(MLPConfig(dropout=0.0))

        metrics = train_local_model(
            model,
            features,
            labels,
            local_epochs=2,
            batch_size=8,
            learning_rate=0.001,
            random_seed=42,
        )

        self.assertEqual(metrics["num_examples"], 24)
        self.assertTrue(np.isfinite(metrics["loss"]))
        self.assertTrue(np.isfinite(metrics["accuracy"]))
        self.assertGreaterEqual(metrics["duration_seconds"], 0)
        self.assertTrue(
            all(np.isfinite(parameter).all() for parameter in get_model_parameters(model))
        )


class ClientTests(unittest.TestCase):
    def setUp(self):
        self.temp_directory = tempfile.TemporaryDirectory()
        self.artifacts = SyntheticArtifactFixture(self.temp_directory.name)

    def tearDown(self):
        self.temp_directory.cleanup()

    def test_client_rows_follow_original_index_mapping(self):
        for distribution in ("iid", "noniid"):
            client_features, client_labels, original_indices = load_client_partition(
                2,
                distribution,
                self.temp_directory.name,
            )
            expected_indices = self.artifacts.client_partitions[2]
            np.testing.assert_array_equal(original_indices, expected_indices)

            train_positions = {
                int(index): position
                for position, index in enumerate(self.artifacts.train_indices)
            }
            expected_positions = [
                train_positions[int(index)] for index in expected_indices
            ]
            np.testing.assert_array_equal(
                client_features,
                self.artifacts.X_train[expected_positions],
            )
            np.testing.assert_array_equal(
                client_labels,
                self.artifacts.y_train[expected_positions],
            )
            self.assertTrue(
                set(original_indices).isdisjoint(self.artifacts.test_indices)
            )

    def test_flower_client_interface_and_local_fit_evaluate(self):
        client = VANETFlowerClient(
            client_id=1,
            distribution="iid",
            artifact_dir=self.temp_directory.name,
            local_epochs=1,
            batch_size=4,
            learning_rate=0.001,
        )
        self.assertIsInstance(client, NumPyClient)
        self.assertIsInstance(client.to_client(), Client)

        initial_parameters = client.get_parameters({})
        updated, sample_count, fit_metrics = client.fit(
            initial_parameters,
            {"local_epochs": 1, "batch_size": 4, "random_seed": 13},
        )
        self.assertEqual(sample_count, len(self.artifacts.client_partitions[1]))
        self.assertTrue(np.isfinite(fit_metrics["loss"]))
        self.assertTrue(all(np.isfinite(value).all() for value in updated))

        loss, eval_count, eval_metrics = client.evaluate(updated, {})
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(eval_count, sample_count)
        self.assertTrue(np.isfinite(eval_metrics["accuracy"]))

        self.assertTrue(
            set(client.original_indices).issubset(set(self.artifacts.train_indices))
        )
        self.assertTrue(
            set(client.original_indices).isdisjoint(set(self.artifacts.test_indices))
        )
        self.assertNotIn("X_test", client.__dict__)
        self.assertNotIn("y_test", client.__dict__)

    def test_client_rejects_input_dimension_not_matching_schema(self):
        with self.assertRaises(ValueError):
            VANETFlowerClient(
                client_id=0,
                artifact_dir=self.temp_directory.name,
                model_config=MLPConfig(input_dim=10),
            )


if __name__ == "__main__":
    unittest.main()
