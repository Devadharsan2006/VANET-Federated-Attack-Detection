from dataclasses import dataclass

import torch
from torch import nn

from federated_learning.config import MLP_CONFIG


@dataclass(frozen=True)
class MLPConfig:
    input_dim: int = MLP_CONFIG["input_dim"]
    hidden_dims: tuple[int, ...] = MLP_CONFIG["hidden_dims"]
    activation: str = MLP_CONFIG["activation"]
    dropout: float = MLP_CONFIG["dropout"]
    output_dim: int = MLP_CONFIG["output_dim"]

    def __post_init__(self):
        if self.input_dim <= 0:
            raise ValueError("input_dim must be greater than zero")
        if not self.hidden_dims or any(width <= 0 for width in self.hidden_dims):
            raise ValueError("hidden_dims must contain positive layer widths")
        if self.activation not in {"relu", "tanh", "gelu"}:
            raise ValueError("activation must be one of: relu, tanh, gelu")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")
        if self.output_dim != 1:
            raise ValueError("Binary classification requires exactly one output logit")


class VANETMLP(nn.Module):
    """Configurable MLP producing one binary-classification logit per row."""

    def __init__(self, config: MLPConfig | None = None):
        super().__init__()
        self.config = config or MLPConfig()

        activation_types = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
        }
        layers: list[nn.Module] = []
        layer_widths = (self.config.input_dim, *self.config.hidden_dims)
        for input_width, output_width in zip(layer_widths, layer_widths[1:]):
            layers.append(nn.Linear(input_width, output_width))
            layers.append(activation_types[self.config.activation]())
            if self.config.dropout:
                layers.append(nn.Dropout(self.config.dropout))
        layers.append(nn.Linear(self.config.hidden_dims[-1], self.config.output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)
