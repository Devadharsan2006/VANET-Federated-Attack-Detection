from collections.abc import Mapping, Sequence

import numpy as np
import torch
from torch import nn


def _validated_arrays(
    model: nn.Module,
    parameters: Sequence[np.ndarray],
) -> list[np.ndarray]:
    state = model.state_dict()
    if len(parameters) != len(state):
        raise ValueError(
            f"Expected {len(state)} parameter arrays, received {len(parameters)}"
        )

    validated = []
    for (name, tensor), value in zip(state.items(), parameters):
        if not isinstance(value, np.ndarray):
            raise TypeError(f"Parameter {name} must be a NumPy array")
        if value.shape != tuple(tensor.shape):
            raise ValueError(
                f"Parameter {name} has shape {value.shape}; "
                f"expected {tuple(tensor.shape)}"
            )
        if not np.issubdtype(value.dtype, np.floating):
            raise TypeError(f"Parameter {name} must have a floating-point dtype")
        if not np.isfinite(value).all():
            raise ValueError(f"Parameter {name} contains non-finite values")
        validated.append(value)
    return validated


def get_model_parameters(model: nn.Module) -> list[np.ndarray]:
    parameters = [
        tensor.detach().cpu().numpy().copy()
        for tensor in model.state_dict().values()
    ]
    _validated_arrays(model, parameters)
    return parameters


def set_model_parameters(
    model: nn.Module,
    parameters: Sequence[np.ndarray],
) -> None:
    arrays = _validated_arrays(model, parameters)
    current_state = model.state_dict()
    updated_state = {
        name: torch.as_tensor(array, dtype=tensor.dtype, device=tensor.device)
        for (name, tensor), array in zip(current_state.items(), arrays)
    }
    model.load_state_dict(updated_state, strict=True)


def validate_parameter_mapping(
    model: nn.Module,
    parameters: Mapping[str, np.ndarray],
) -> list[np.ndarray]:
    expected_names = list(model.state_dict())
    if list(parameters) != expected_names:
        raise ValueError(
            "Parameter mapping keys and ordering must match the model state_dict"
        )
    return _validated_arrays(model, [parameters[name] for name in expected_names])
