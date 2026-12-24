import csv
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from flwr.client import Client
from flwr.common import Context, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server import ServerConfig
from flwr.server.client_proxy import ClientProxy
from flwr.common import Code, FitRes, Parameters, Scalar
from flwr.server.client_manager import ClientManager
from flwr.server.strategy import FedAvg
from flwr.simulation import start_simulation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated_learning.clients.client import VANETFlowerClient
from federated_learning.clients.local_training import evaluate_local_model
from federated_learning.config import (
    CLIENT_CONFIG,
    DATASET_CONFIG,
    MLP_CONFIG,
    SELECTED_FEATURES,
    SERVER_CONFIG,
)
from federated_learning.models.mlp import MLPConfig, VANETMLP
from federated_learning.server.fedavg import FedAvgAggregator
from federated_learning.utils.model_parameters import (
    get_model_parameters,
    set_model_parameters,
)
from federated_learning.utils.dataset_audit import audit_duplicate_data
from federated_learning.utils.evaluation import (
    binary_classification_metrics,
    binary_classification_report,
)


class TrackingFedAvg(FedAvg):
    """Flower FedAvg strategy with strict update validation and round logging."""

    def __init__(
        self,
        initial_parameters: list[np.ndarray],
        parameter_names: list[str],
        expected_clients: int,
        evaluate_fn,
        local_epochs: int,
        batch_size: int,
        learning_rate: float,
        random_seed: int,
    ):
        if len(initial_parameters) != len(parameter_names):
            raise ValueError("Initial model parameter names and arrays do not align")
        self.parameter_names = parameter_names
        self.expected_clients = expected_clients
        self.expected_parameters = {
            name: value.copy()
            for name, value in zip(parameter_names, initial_parameters)
        }
        self.model_parameter_count = sum(value.size for value in initial_parameters)
        self.model_payload_bytes = sum(value.nbytes for value in initial_parameters)
        self.aggregator = FedAvgAggregator(self.expected_parameters)
        self.latest_parameters = [value.copy() for value in initial_parameters]
        self.round_history: list[dict[str, Any]] = []
        self.round_started_at: dict[int, float] = {}

        super().__init__(
            fraction_fit=SERVER_CONFIG["fit_fraction"],
            fraction_evaluate=SERVER_CONFIG["evaluate_fraction"],
            min_fit_clients=expected_clients,
            min_evaluate_clients=expected_clients,
            min_available_clients=expected_clients,
            evaluate_fn=evaluate_fn,
            evaluate_metrics_aggregation_fn=lambda metrics: {
                "accuracy": _weighted_client_metric(metrics, "accuracy")
            },
            on_fit_config_fn=lambda _round: {
                "local_epochs": local_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "random_seed": random_seed,
            },
            accept_failures=False,
            initial_parameters=ndarrays_to_parameters(initial_parameters),
            inplace=False,
        )

    def configure_fit(self, server_round, parameters, client_manager):
        instructions = super().configure_fit(server_round, parameters, client_manager)
        self.round_started_at[server_round] = time.perf_counter()
        return instructions

    def aggregate_fit(
        self,
        server_round: int,
        results: list[tuple[ClientProxy, FitRes]],
        failures: list,
    ) -> tuple[Parameters | None, dict[str, Scalar]]:
        if failures:
            raise RuntimeError(
                f"Round {server_round} had {len(failures)} client failure(s); "
                "strict FedAvg requires all selected clients."
            )
        if len(results) != self.expected_clients:
            raise RuntimeError(
                f"Round {server_round} received {len(results)} updates; "
                f"expected {self.expected_clients}."
            )

        client_updates = []
        sample_counts = []
        client_records = []
        client_ids = set()
        reported_client_ids = set()
        for proxy, fit_result in results:
            if fit_result.status.code != Code.OK:
                raise RuntimeError(
                    f"Client {proxy.cid} returned status {fit_result.status.code}"
                )
            if proxy.cid in client_ids:
                raise RuntimeError(f"Duplicate update received from client {proxy.cid}")
            client_ids.add(proxy.cid)

            arrays = parameters_to_ndarrays(fit_result.parameters)
            if len(arrays) != len(self.parameter_names):
                raise ValueError(
                    f"Client {proxy.cid} returned {len(arrays)} arrays; "
                    f"expected {len(self.parameter_names)}"
                )
            client_updates.append(
                dict(zip(self.parameter_names, arrays, strict=True))
            )
            sample_counts.append(fit_result.num_examples)
            metrics = fit_result.metrics
            reported_client_id = int(metrics["client_id"])
            if not 0 <= reported_client_id < self.expected_clients:
                raise ValueError(
                    f"Client update reports invalid client id {reported_client_id}"
                )
            if reported_client_id in reported_client_ids:
                raise ValueError(
                    f"Duplicate update reported for client {reported_client_id}"
                )
            reported_client_ids.add(reported_client_id)
            loss = float(metrics["loss"])
            accuracy = float(metrics["accuracy"])
            duration = float(metrics["duration_seconds"])
            if (
                not np.isfinite(loss)
                or not np.isfinite(accuracy)
                or not 0.0 <= accuracy <= 1.0
                or not np.isfinite(duration)
                or duration < 0
            ):
                raise ValueError(f"Client {reported_client_id} returned invalid metrics")
            client_records.append(
                {
                    "client_id": str(reported_client_id),
                    "num_examples": int(fit_result.num_examples),
                    "loss": loss,
                    "accuracy": accuracy,
                    "training_duration_seconds": duration,
                    "model_update_bytes": int(sum(array.nbytes for array in arrays)),
                }
            )
        if reported_client_ids != set(range(self.expected_clients)):
            raise RuntimeError("Round updates do not cover every configured client id")

        aggregation_started = time.perf_counter()
        aggregated = self.aggregator.aggregate(client_updates, sample_counts)
        aggregation_duration = time.perf_counter() - aggregation_started
        self.latest_parameters = [
            aggregated[name].copy() for name in self.parameter_names
        ]

        total_samples = sum(sample_counts)
        weighted_loss = sum(
            record["loss"] * record["num_examples"] for record in client_records
        ) / total_samples
        weighted_accuracy = sum(
            record["accuracy"] * record["num_examples"]
            for record in client_records
        ) / total_samples
        estimated_upload_bytes = sum(
            record["model_update_bytes"] for record in client_records
        )
        estimated_download_bytes = self.model_payload_bytes * len(results)
        fit_duration = time.perf_counter() - self.round_started_at.get(
            server_round,
            aggregation_started,
        )

        round_record = {
            "round": server_round,
            "participating_clients": len(results),
            "sample_counts": {
                record["client_id"]: record["num_examples"]
                for record in client_records
            },
            "local_loss": weighted_loss,
            "local_accuracy": weighted_accuracy,
            "aggregation_duration_seconds": aggregation_duration,
            "fit_duration_seconds": fit_duration,
            "round_duration_seconds": fit_duration,
            "model_parameter_count": self.model_parameter_count,
            "model_payload_bytes_per_client": self.model_payload_bytes,
            "estimated_upload_volume_bytes": estimated_upload_bytes,
            "estimated_download_volume_bytes": estimated_download_bytes,
            "estimated_total_communication_volume_bytes": (
                estimated_upload_bytes + estimated_download_bytes
            ),
            "clients": client_records,
        }
        self.round_history.append(round_record)

        metrics: dict[str, Scalar] = {
            "local_loss": float(weighted_loss),
            "local_accuracy": float(weighted_accuracy),
            "aggregation_duration_seconds": float(aggregation_duration),
            "fit_duration_seconds": float(fit_duration),
            "participating_clients": len(results),
            "estimated_upload_volume_bytes": int(estimated_upload_bytes),
            "estimated_download_volume_bytes": int(estimated_download_bytes),
        }
        return ndarrays_to_parameters(self.latest_parameters), metrics

    def aggregate_evaluate(self, server_round, results, failures):
        aggregated = super().aggregate_evaluate(server_round, results, failures)
        if server_round and self.round_history and results:
            self.round_history[-1]["round_duration_seconds"] = (
                time.perf_counter()
                - self.round_started_at.pop(server_round, time.perf_counter())
            )
        return aggregated


def _read_global_test_data(artifact_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    split_path = artifact_dir / "global_split.npz"
    if not split_path.is_file():
        raise FileNotFoundError(f"Global split artifact not found: {split_path}")
    with np.load(split_path, allow_pickle=False) as split:
        features = split["X_test"]
        labels = split["y_test"]
    if features.ndim != 2 or features.shape[1] != len(SELECTED_FEATURES):
        raise ValueError("Global test features do not match the selected schema")
    if len(features) != len(labels) or not len(labels):
        raise ValueError("Global test features and labels are empty or misaligned")
    if not np.isfinite(features).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError("Global test data contains invalid values or labels")
    return features, labels


def _weighted_client_metric(values: list[tuple[int, dict]], metric_name: str) -> float:
    total = sum(num_examples for num_examples, _ in values)
    if total <= 0:
        raise ValueError("Cannot aggregate metrics with zero examples")
    return sum(
        float(metrics[metric_name]) * num_examples
        for num_examples, metrics in values
    ) / total


def _validate_partition_artifacts(
    artifact_dir: Path,
    distribution: str,
    num_clients: int,
) -> dict[str, Any]:
    split_path = artifact_dir / "global_split.npz"
    partition_path = artifact_dir / f"{distribution}_partitions.npz"
    metadata_path = artifact_dir / "partition_metadata.json"
    schema_path = artifact_dir / "feature_schema.json"
    for path in (split_path, partition_path, metadata_path, schema_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required FL artifact not found: {path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if schema.get("feature_columns") != SELECTED_FEATURES:
        raise ValueError("Saved feature order does not match the model schema")
    if metadata.get("test_indices_excluded") is not True:
        raise ValueError("Partition metadata does not confirm test exclusion")
    if int(metadata.get("num_clients", -1)) != num_clients:
        raise ValueError(
            f"Artifacts configure {metadata.get('num_clients')} clients, "
            f"but the server is configured for {num_clients}"
        )

    with np.load(split_path, allow_pickle=False) as split:
        train_indices = split["train_indices"].astype(np.int64, copy=False)
        test_indices = split["test_indices"].astype(np.int64, copy=False)
    if len(np.unique(train_indices)) != len(train_indices):
        raise ValueError("Global training indices contain duplicates")
    if len(np.unique(test_indices)) != len(test_indices):
        raise ValueError("Global test indices contain duplicates")
    train_set = set(train_indices.tolist())
    test_set = set(test_indices.tolist())
    if train_set & test_set:
        raise ValueError("Global training and test indices overlap")

    expected_keys = {f"client_{client_id}" for client_id in range(num_clients)}
    with np.load(partition_path, allow_pickle=False) as partitions:
        if set(partitions.files) != expected_keys:
            raise ValueError(
                f"{distribution} partition client keys must be "
                f"{sorted(expected_keys)}, found {sorted(partitions.files)}"
            )
        all_client_indices = []
        for client_id in range(num_clients):
            key = f"client_{client_id}"
            indices = partitions[key].astype(np.int64, copy=False)
            if len(indices) == 0:
                raise ValueError(f"{key} has no training records")
            client_stats = metadata[distribution].get(str(client_id))
            if client_stats is None or client_stats.get("sample_count") != len(indices):
                raise ValueError(
                    f"{key} sample count does not match partition metadata"
                )
            if len(np.unique(indices)) != len(indices):
                raise ValueError(f"{key} contains duplicate training records")
            if not set(indices.tolist()).issubset(train_set):
                raise ValueError(f"{key} contains records outside global training data")
            if set(indices.tolist()) & test_set:
                raise ValueError(f"{key} contains test records")
            all_client_indices.extend(indices.tolist())
    if len(all_client_indices) != len(set(all_client_indices)):
        raise ValueError("Client partitions overlap")
    if set(all_client_indices) != train_set:
        raise ValueError("Client partitions do not cover the complete training set")

    return metadata


def _save_experiment(
    output_dir: Path,
    distribution: str,
    config: dict[str, Any],
    model: VANETMLP,
    round_history: list[dict[str, Any]],
    global_evaluations: dict[int, dict[str, Any]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    model_state = {
        name: tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    torch.save(
        {
            "state_dict": model_state,
            "model_config": config["model"],
            "feature_columns": SELECTED_FEATURES,
            "experiment": distribution,
        },
        output_dir / "global_model.pt",
    )
    (output_dir / "training_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    history = []
    for record in round_history:
        global_metrics = global_evaluations.get(record["round"], {})
        history.append(
            {
                **record,
                "global_evaluation_loss": global_metrics.get("loss"),
                "global_evaluation_accuracy": global_metrics.get("accuracy"),
                "global_evaluation_metrics": global_metrics,
            }
        )
    (output_dir / "round_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "round_history.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        fieldnames = [
            "round",
            "participating_clients",
            "sample_counts",
            "local_loss",
            "local_accuracy",
            "client_training_durations",
            "aggregation_duration_seconds",
            "fit_duration_seconds",
            "global_evaluation_loss",
            "global_evaluation_accuracy",
            "global_evaluation_precision",
            "global_evaluation_recall",
            "global_evaluation_f1_score",
            "global_evaluation_fpr",
            "global_evaluation_fnr",
            "global_evaluation_tn",
            "global_evaluation_fp",
            "global_evaluation_fn",
            "global_evaluation_tp",
            "global_evaluation_confusion_matrix",
            "round_duration_seconds",
            "model_parameter_count",
            "model_payload_bytes_per_client",
            "estimated_upload_volume_bytes",
            "estimated_download_volume_bytes",
            "estimated_total_communication_volume_bytes",
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for record in history:
            writer.writerow(
                {
                    "round": record["round"],
                    "participating_clients": record["participating_clients"],
                    "sample_counts": json.dumps(record["sample_counts"]),
                    "local_loss": record["local_loss"],
                    "local_accuracy": record["local_accuracy"],
                    "client_training_durations": json.dumps(
                        {
                            client["client_id"]: client[
                                "training_duration_seconds"
                            ]
                            for client in record["clients"]
                        }
                    ),
                    "aggregation_duration_seconds": record[
                        "aggregation_duration_seconds"
                    ],
                    "fit_duration_seconds": record["fit_duration_seconds"],
                    "global_evaluation_loss": record[
                        "global_evaluation_loss"
                    ],
                    "global_evaluation_accuracy": record[
                        "global_evaluation_accuracy"
                    ],
                    **{
                        f"global_evaluation_{metric_name}": (
                            json.dumps(record["global_evaluation_metrics"].get(metric_name))
                            if metric_name == "confusion_matrix"
                            else record["global_evaluation_metrics"].get(metric_name)
                        )
                        for metric_name in (
                            "precision",
                            "recall",
                            "f1_score",
                            "fpr",
                            "fnr",
                            "tn",
                            "fp",
                            "fn",
                            "tp",
                            "confusion_matrix",
                        )
                    },
                    "round_duration_seconds": record["round_duration_seconds"],
                    "model_parameter_count": record["model_parameter_count"],
                    "model_payload_bytes_per_client": record[
                        "model_payload_bytes_per_client"
                    ],
                    "estimated_upload_volume_bytes": record[
                        "estimated_upload_volume_bytes"
                    ],
                    "estimated_download_volume_bytes": record[
                        "estimated_download_volume_bytes"
                    ],
                    "estimated_total_communication_volume_bytes": record[
                        "estimated_total_communication_volume_bytes"
                    ],
                }
            )


def _write_phase6_artifacts(
    output_dir: Path,
    config: dict[str, Any],
    round_history: list[dict[str, Any]],
    global_evaluations: dict[int, dict[str, Any]],
    y_test: np.ndarray,
    final_predictions: np.ndarray,
    client_distribution: dict[str, Any],
    dataset_summary: dict[str, Any] | None,
    duplicate_audit: dict[str, Any] | None,
    experiment_started_at: datetime,
    experiment_duration_seconds: float,
    parameters_changed: bool,
) -> None:
    final_metrics = global_evaluations[config["num_rounds"]]
    verified_metrics = binary_classification_metrics(y_test, final_predictions)
    if final_metrics["confusion_matrix"] != verified_metrics["confusion_matrix"]:
        raise ValueError("Final metrics do not match predictions on the global test set")
    if not np.isclose(final_metrics["accuracy"], verified_metrics["accuracy"]):
        raise ValueError("Final accuracy does not match the global test predictions")
    classification_report = binary_classification_report(y_test, final_predictions)

    (output_dir / "model_config.json").write_text(
        json.dumps(config["model"], indent=2),
        encoding="utf-8",
    )
    (output_dir / "client_distribution.json").write_text(
        json.dumps(client_distribution, indent=2),
        encoding="utf-8",
    )
    (output_dir / "classification_report.json").write_text(
        json.dumps(classification_report, indent=2),
        encoding="utf-8",
    )
    confusion_matrix = final_metrics["confusion_matrix"]
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "labels": ["Normal", "Attack"],
                "matrix": confusion_matrix,
                "tn": final_metrics["tn"],
                "fp": final_metrics["fp"],
                "fn": final_metrics["fn"],
                "tp": final_metrics["tp"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    per_round_metrics = []
    for record in round_history:
        global_metrics = global_evaluations[record["round"]]
        per_round_metrics.append(
            {
                "round": record["round"],
                "global_evaluation_loss": global_metrics["loss"],
                "participating_clients": record["participating_clients"],
                "sample_counts": record["sample_counts"],
                "local_loss": record["local_loss"],
                "local_accuracy": record["local_accuracy"],
                "aggregation_duration_seconds": record[
                    "aggregation_duration_seconds"
                ],
                "fit_duration_seconds": record["fit_duration_seconds"],
                "round_duration_seconds": record["round_duration_seconds"],
                "clients": record["clients"],
                "global_metrics": global_metrics,
            }
        )
    (output_dir / "metrics.json").write_text(
        json.dumps(
            {
                "positive_class": "Attack",
                "final_global_test_metrics": final_metrics,
                "per_round_metrics": per_round_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    metric_fields = [
        "round",
        "participating_clients",
        "global_evaluation_loss",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "fpr",
        "fnr",
        "tn",
        "fp",
        "fn",
        "tp",
        "confusion_matrix",
        "local_loss",
        "local_accuracy",
        "aggregation_duration_seconds",
        "fit_duration_seconds",
        "round_duration_seconds",
        "estimated_upload_volume_bytes",
        "estimated_download_volume_bytes",
        "estimated_total_communication_volume_bytes",
    ]
    with (output_dir / "metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=metric_fields)
        writer.writeheader()
        for record in round_history:
            metrics = global_evaluations[record["round"]]
            writer.writerow(
                {
                    "round": record["round"],
                    "participating_clients": record["participating_clients"],
                    "global_evaluation_loss": metrics["loss"],
                    **{
                        key: json.dumps(metrics[key])
                        if key == "confusion_matrix"
                        else metrics[key]
                        for key in (
                            "accuracy",
                            "precision",
                            "recall",
                            "f1_score",
                            "fpr",
                            "fnr",
                            "tn",
                            "fp",
                            "fn",
                            "tp",
                            "confusion_matrix",
                        )
                    },
                    "local_loss": record["local_loss"],
                    "local_accuracy": record["local_accuracy"],
                    "aggregation_duration_seconds": record[
                        "aggregation_duration_seconds"
                    ],
                    "fit_duration_seconds": record["fit_duration_seconds"],
                    "round_duration_seconds": record["round_duration_seconds"],
                    "estimated_upload_volume_bytes": record[
                        "estimated_upload_volume_bytes"
                    ],
                    "estimated_download_volume_bytes": record[
                        "estimated_download_volume_bytes"
                    ],
                    "estimated_total_communication_volume_bytes": record[
                        "estimated_total_communication_volume_bytes"
                    ],
                }
            )

    communication_rounds = [
        {
            "round": record["round"],
            "model_parameter_count": record["model_parameter_count"],
            "model_payload_bytes_per_client": record[
                "model_payload_bytes_per_client"
            ],
            "estimated_upload_volume_bytes": record[
                "estimated_upload_volume_bytes"
            ],
            "estimated_download_volume_bytes": record[
                "estimated_download_volume_bytes"
            ],
            "estimated_total_communication_volume_bytes": record[
                "estimated_total_communication_volume_bytes"
            ],
        }
        for record in round_history
    ]
    communication_totals = {
        key: int(sum(record[key] for record in communication_rounds))
        for key in (
            "estimated_upload_volume_bytes",
            "estimated_download_volume_bytes",
            "estimated_total_communication_volume_bytes",
        )
    }
    (output_dir / "communication_measurements.json").write_text(
        json.dumps(
            {
                "measurement": "estimated_raw_numpy_parameter_payload",
                "wireless_communication_measured": False,
                "parameter_count": round_history[0]["model_parameter_count"],
                "model_payload_bytes_per_client": round_history[0][
                    "model_payload_bytes_per_client"
                ],
                "per_round": communication_rounds,
                "totals": communication_totals,
                "protocol_overhead_included": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "timing_measurements.json").write_text(
        json.dumps(
            {
                "timings_are_measured": True,
                "experiment_duration_seconds": experiment_duration_seconds,
                "local_training_duration_sum_seconds": sum(
                    client["training_duration_seconds"]
                    for record in round_history
                    for client in record["clients"]
                ),
                "aggregation_duration_sum_seconds": sum(
                    record["aggregation_duration_seconds"]
                    for record in round_history
                ),
                "round_wall_duration_sum_seconds": sum(
                    record["round_duration_seconds"]
                    for record in round_history
                ),
                "per_round": [
                    {
                        "round": record["round"],
                        "local_training_duration_seconds": {
                            client["client_id"]: client[
                                "training_duration_seconds"
                            ]
                            for client in record["clients"]
                        },
                        "aggregation_duration_seconds": record[
                            "aggregation_duration_seconds"
                        ],
                        "round_duration_seconds": record["round_duration_seconds"],
                    }
                    for record in round_history
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "experiment_metadata.json").write_text(
        json.dumps(
            {
                "experiment_started_at": experiment_started_at.isoformat(),
                "experiment_completed_at": datetime.now().astimezone().isoformat(),
                "flower_simulation_completed": True,
                "global_model_parameters_changed": parameters_changed,
                "dataset_summary": dataset_summary,
                "duplicate_data_audit": duplicate_audit,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def run_federated_experiment(
    distribution: str,
    artifact_dir: str | Path = "federated_learning/results",
    output_root: str | Path = "federated_learning/results/experiments",
    num_rounds: int = SERVER_CONFIG["num_rounds"],
    num_clients: int = CLIENT_CONFIG["num_clients"],
    local_epochs: int = CLIENT_CONFIG["local_epochs"],
    batch_size: int = CLIENT_CONFIG["batch_size"],
    learning_rate: float = CLIENT_CONFIG["learning_rate"],
    random_seed: int = CLIENT_CONFIG["random_seed"],
    model_config: MLPConfig | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    if distribution not in {"iid", "noniid"}:
        raise ValueError("distribution must be 'iid' or 'noniid'")
    if num_rounds <= 0 or num_clients <= 0:
        raise ValueError("num_rounds and num_clients must be positive")
    if local_epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("local_epochs, batch_size and learning_rate must be positive")

    artifact_dir = Path(artifact_dir)
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    output_root = Path(output_root)
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    partition_metadata = _validate_partition_artifacts(
        artifact_dir,
        distribution,
        num_clients,
    )
    dataset_summary_path = artifact_dir / "dataset_summary.json"
    dataset_summary = (
        json.loads(dataset_summary_path.read_text(encoding="utf-8"))
        if dataset_summary_path.is_file()
        else None
    )
    duplicate_audit = None
    if dataset_summary is not None and dataset_summary.get("source_csv"):
        duplicate_audit = audit_duplicate_data(
            dataset_summary["source_csv"],
            artifact_dir,
            num_clients,
        )
    X_test, y_test = _read_global_test_data(artifact_dir)
    resolved_model_config = model_config or MLPConfig(**MLP_CONFIG)
    if resolved_model_config.input_dim != len(SELECTED_FEATURES):
        raise ValueError("Server model input dimension does not match the data schema")

    torch.manual_seed(random_seed)
    global_model = VANETMLP(resolved_model_config)
    initial_parameters = get_model_parameters(global_model)
    parameter_names = list(global_model.state_dict())
    global_evaluations: dict[int, dict[str, Any]] = {}

    def evaluate_global(
        server_round: int,
        parameters: list[np.ndarray],
        _config: dict,
    ) -> tuple[float, dict[str, Scalar]]:
        set_model_parameters(global_model, parameters)
        metrics = evaluate_local_model(global_model, X_test, y_test)
        global_evaluations[server_round] = metrics
        return metrics["loss"], {"accuracy": metrics["accuracy"]}

    strategy = TrackingFedAvg(
        initial_parameters=initial_parameters,
        parameter_names=parameter_names,
        expected_clients=num_clients,
        evaluate_fn=evaluate_global,
        local_epochs=local_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        random_seed=random_seed,
    )

    def client_fn(context: Context) -> Client:
        client_id = int(context.node_config["partition-id"])
        client = VANETFlowerClient(
            client_id=client_id,
            distribution=distribution,
            artifact_dir=artifact_dir,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            random_seed=random_seed,
            model_config=resolved_model_config,
        )
        return client.to_client()

    experiment_started_at = datetime.now().astimezone()
    experiment_started_perf = time.perf_counter()
    history = start_simulation(
        client_fn=client_fn,
        num_clients=num_clients,
        config=ServerConfig(num_rounds=num_rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
        ray_init_args={
            "include_dashboard": False,
            "ignore_reinit_error": True,
            "num_cpus": num_clients,
        },
    )

    if len(strategy.round_history) != num_rounds:
        raise RuntimeError(
            f"Completed {len(strategy.round_history)} rounds; expected {num_rounds}"
        )
    set_model_parameters(global_model, strategy.latest_parameters)
    if num_rounds not in global_evaluations:
        raise RuntimeError("The final global test evaluation was not recorded")
    final_parameters = get_model_parameters(global_model)
    parameters_changed = any(
        not np.array_equal(initial, final)
        for initial, final in zip(initial_parameters, final_parameters, strict=True)
    )
    if not parameters_changed:
        raise RuntimeError("Global model parameters did not change during training")
    global_model.eval()
    with torch.no_grad():
        final_logits = global_model(
            torch.as_tensor(X_test, dtype=torch.float32)
        )
        final_predictions = (
            (final_logits >= 0).to(torch.int64).cpu().numpy()
        )

    experiment_run_id = run_id or experiment_started_at.strftime("%Y%m%d_%H%M%S_%f")
    run_dir = output_root / distribution / experiment_run_id
    model_parameter_count = sum(parameter.size for parameter in initial_parameters)
    model_payload_bytes = sum(parameter.nbytes for parameter in initial_parameters)
    config = {
        "experiment": distribution,
        "run_id": experiment_run_id,
        "num_clients": num_clients,
        "num_rounds": num_rounds,
        "fit_fraction": SERVER_CONFIG["fit_fraction"],
        "local_epochs": local_epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "random_seed": random_seed,
        "model": asdict(resolved_model_config),
        "test_samples": len(y_test),
        "flower_version": "1.13.1",
        "aggregation": "FedAvg",
        "model_parameter_count": model_parameter_count,
        "model_payload_bytes_per_client": model_payload_bytes,
        "dataset_summary": dataset_summary,
        "duplicate_data_audit": duplicate_audit,
        "partitioning": {
            "dirichlet_alpha": partition_metadata.get("dirichlet_alpha"),
            "distribution_client_statistics": partition_metadata[distribution],
        },
    }
    _save_experiment(
        run_dir,
        distribution,
        config,
        global_model,
        strategy.round_history,
        global_evaluations,
    )
    _write_phase6_artifacts(
        run_dir,
        config,
        strategy.round_history,
        global_evaluations,
        y_test,
        final_predictions,
        partition_metadata[distribution],
        dataset_summary,
        duplicate_audit,
        experiment_started_at,
        time.perf_counter() - experiment_started_perf,
        parameters_changed,
    )
    return {
        "output_dir": str(run_dir),
        "run_id": experiment_run_id,
        "rounds": len(strategy.round_history),
        "history": history,
    }


def main(distribution: str, argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description=f"Run the Flower FedAvg {distribution.upper()} experiment."
    )
    parser.add_argument("--artifact-dir", default="federated_learning/results")
    parser.add_argument(
        "--output-root",
        default="federated_learning/results/experiments",
    )
    parser.add_argument("--rounds", type=int, default=SERVER_CONFIG["num_rounds"])
    parser.add_argument("--clients", type=int, default=CLIENT_CONFIG["num_clients"])
    parser.add_argument(
        "--local-epochs",
        type=int,
        default=CLIENT_CONFIG["local_epochs"],
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=CLIENT_CONFIG["batch_size"],
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=CLIENT_CONFIG["learning_rate"],
    )
    parser.add_argument("--seed", type=int, default=CLIENT_CONFIG["random_seed"])
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)
    result = run_federated_experiment(
        distribution=distribution,
        artifact_dir=args.artifact_dir,
        output_root=args.output_root,
        num_rounds=args.rounds,
        num_clients=args.clients,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        random_seed=args.seed,
        run_id=args.run_id,
    )
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "history"}
        )
    )
