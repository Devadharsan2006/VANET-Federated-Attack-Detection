from pathlib import Path

import numpy as np
import torch
from flwr.client import NumPyClient

from federated_learning.clients.client_data import load_client_partition
from federated_learning.clients.local_training import (
    evaluate_local_model,
    train_local_model,
)
from federated_learning.config import (
    CLIENT_CONFIG,
    MLP_CONFIG,
    SELECTED_FEATURES,
)
from federated_learning.models.mlp import MLPConfig, VANETMLP
from federated_learning.utils.model_parameters import (
    get_model_parameters,
    set_model_parameters,
)


class VANETFlowerClient(NumPyClient):
    """Flower NumPyClient that keeps its assigned training rows local."""

    def __init__(
        self,
        client_id: int,
        distribution: str = CLIENT_CONFIG["distribution"],
        artifact_dir: str | Path = "federated_learning/results",
        local_epochs: int = CLIENT_CONFIG["local_epochs"],
        batch_size: int = CLIENT_CONFIG["batch_size"],
        learning_rate: float = CLIENT_CONFIG["learning_rate"],
        random_seed: int = CLIENT_CONFIG["random_seed"],
        model_config: MLPConfig | None = None,
    ):
        self.client_id = client_id
        self.distribution = distribution
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        resolved_model_config = model_config or MLPConfig(**MLP_CONFIG)
        if resolved_model_config.input_dim != len(SELECTED_FEATURES):
            raise ValueError(
                f"Client model input dimension must match the "
                f"{len(SELECTED_FEATURES)}-feature dataset schema"
            )
        self.model = VANETMLP(resolved_model_config)
        self.features, self.labels, self.original_indices = load_client_partition(
            client_id,
            distribution,
            artifact_dir,
        )

    def get_parameters(self, config=None) -> list[np.ndarray]:
        return get_model_parameters(self.model)

    def fit(self, parameters, config):
        set_model_parameters(self.model, parameters)
        local_epochs = int(config.get("local_epochs", self.local_epochs))
        batch_size = int(config.get("batch_size", self.batch_size))
        learning_rate = float(config.get("learning_rate", self.learning_rate))
        random_seed = int(config.get("random_seed", self.random_seed))

        torch.manual_seed(random_seed + self.client_id)
        metrics = train_local_model(
            self.model,
            self.features,
            self.labels,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            random_seed=random_seed + self.client_id,
        )
        return (
            get_model_parameters(self.model),
            len(self.labels),
            {
                "loss": float(metrics["loss"]),
                "accuracy": float(metrics["accuracy"]),
                "duration_seconds": float(metrics["duration_seconds"]),
                "client_id": self.client_id,
            },
        )

    def evaluate(self, parameters, config):
        set_model_parameters(self.model, parameters)
        metrics = evaluate_local_model(self.model, self.features, self.labels)
        return (
            float(metrics["loss"]),
            len(self.labels),
            {
                "accuracy": float(metrics["accuracy"]),
                "client_id": self.client_id,
            },
        )

