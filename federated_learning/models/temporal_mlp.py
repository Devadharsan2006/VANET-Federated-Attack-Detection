"""Compact LayerNorm+SiLU MLP for 18-feature temporal VANET attack detection."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TemporalMLPConfig:
    input_dim: int = 18
    hidden_dims: tuple[int, ...] = (128, 64, 32)
    dropout: float = 0.05
    output_dim: int = 1


class VANETTemporalMLP(nn.Module):
    """High-accuracy temporal BSM classifier (~12.7k params, ~50 KB payload)."""

    def __init__(self, config: TemporalMLPConfig | None = None):
        super().__init__()
        self.config = config or TemporalMLPConfig()
        layers: list[nn.Module] = []
        dims = (self.config.input_dim, *self.config.hidden_dims)
        for idx, (in_d, out_d) in enumerate(zip(dims, dims[1:])):
            layers.append(nn.Linear(in_d, out_d))
            if idx < len(self.config.hidden_dims) - 1:
                layers.append(nn.LayerNorm(out_d))
            layers.append(nn.SiLU())
            if self.config.dropout > 0 and idx < len(self.config.hidden_dims) - 1:
                layers.append(nn.Dropout(self.config.dropout))
        layers.append(nn.Linear(self.config.hidden_dims[-1], self.config.output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)
