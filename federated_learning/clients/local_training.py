import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from federated_learning.utils.evaluation import binary_classification_metrics


def _as_tensors(
    features: np.ndarray,
    labels: np.ndarray,
    input_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.asarray(features)
    y = np.asarray(labels)
    if x.ndim != 2 or x.shape[1] != input_dim:
        raise ValueError(f"Features must have shape (n, {input_dim})")
    if y.ndim != 1 or len(y) != len(x):
        raise ValueError("Labels must be a 1D array aligned with the feature rows")
    if len(x) == 0:
        raise ValueError("Local training data cannot be empty")
    if not np.issubdtype(x.dtype, np.number) or not np.isfinite(x).all():
        raise ValueError("Features must be finite numeric values")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Binary labels must contain only 0 and 1")
    return (
        torch.as_tensor(x, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )


def evaluate_local_model(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
) -> dict[str, Any]:
    x, y = _as_tensors(features, labels, model.config.input_dim)
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        predictions = (logits >= 0).to(torch.int64).cpu().numpy()
    metrics = binary_classification_metrics(y.cpu().numpy(), predictions)
    return {"loss": float(loss.item()), **metrics}


def train_local_model(
    model: nn.Module,
    features: np.ndarray,
    labels: np.ndarray,
    local_epochs: int = 1,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    random_seed: int = 42,
) -> dict[str, float | int]:
    if local_epochs <= 0:
        raise ValueError("local_epochs must be greater than zero")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be greater than zero")

    x, y = _as_tensors(features, labels, model.config.input_dim)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(random_seed)
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=batch_size,
        shuffle=True,
        generator=loader_generator,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    started_at = time.perf_counter()
    model.train()
    for _ in range(local_epochs):
        for batch_features, batch_labels in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            loss = criterion(logits, batch_labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Local training produced a non-finite loss")
            loss.backward()
            optimizer.step()

    duration = time.perf_counter() - started_at
    metrics = evaluate_local_model(model, x.numpy(), y.numpy())
    return {
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "num_examples": len(x),
        "duration_seconds": duration,
    }
