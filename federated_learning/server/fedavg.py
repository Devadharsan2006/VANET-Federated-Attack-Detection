from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np


class AggregationStrategy(Protocol):
    def aggregate(
        self,
        client_updates: Sequence[Mapping[str, np.ndarray]],
        sample_counts: Sequence[int],
    ) -> dict[str, np.ndarray]:
        """Return a globally aggregated, name-ordered parameter mapping."""


def aggregate_fedavg(
    client_updates: Sequence[Mapping[str, np.ndarray]],
    sample_counts: Sequence[int],
    expected_parameters: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Aggregate client updates using sample-count-weighted FedAvg."""
    if not client_updates:
        raise ValueError("At least one client update is required")
    if len(client_updates) != len(sample_counts):
        raise ValueError("Each client update must have one sample count")

    total_samples = 0
    for count in sample_counts:
        if isinstance(count, (bool, np.bool_)) or not isinstance(
            count, (int, np.integer)
        ):
            raise TypeError("Client sample counts must be positive integers")
        if count <= 0:
            raise ValueError("Client sample counts must be positive integers")
        total_samples += int(count)

    parameter_names = list(client_updates[0])
    if not parameter_names:
        raise ValueError("Client parameter mappings cannot be empty")
    if expected_parameters is not None and parameter_names != list(expected_parameters):
        raise ValueError("Client parameter names/order do not match the global model")

    for client_id, update in enumerate(client_updates):
        if not isinstance(update, Mapping):
            raise TypeError(f"Client update {client_id} must be a parameter mapping")
        if list(update) != parameter_names:
            raise ValueError(
                f"Client update {client_id} has different parameter names/order"
            )

    aggregated: dict[str, np.ndarray] = {}
    for name in parameter_names:
        values = [update[name] for update in client_updates]
        reference = values[0]
        if not isinstance(reference, np.ndarray):
            raise TypeError(f"Parameter {name} must be a NumPy array")
        if reference.dtype.kind not in "fiub":
            raise TypeError(f"Parameter {name} must have a numeric dtype")
        if expected_parameters is not None:
            expected = expected_parameters[name]
            if not isinstance(expected, np.ndarray):
                raise TypeError(f"Global parameter {name} must be a NumPy array")
            if reference.shape != expected.shape or reference.dtype != expected.dtype:
                raise ValueError(
                    f"Parameter {name} does not match the global model shape/dtype"
                )

        for client_id, value in enumerate(values):
            if not isinstance(value, np.ndarray):
                raise TypeError(f"Client {client_id} parameter {name} is not an array")
            if value.shape != reference.shape:
                raise ValueError(
                    f"Client {client_id} parameter {name} shape {value.shape} "
                    f"does not match {reference.shape}"
                )
            if value.dtype != reference.dtype:
                raise TypeError(
                    f"Client {client_id} parameter {name} dtype {value.dtype} "
                    f"does not match {reference.dtype}"
                )
            if value.dtype.kind == "f" and not np.isfinite(value).all():
                raise ValueError(
                    f"Client {client_id} parameter {name} contains non-finite values"
                )
            if value.dtype.kind in "iub" and not np.array_equal(value, reference):
                raise ValueError(
                    f"Non-floating buffer {name} differs between clients; "
                    "it cannot be averaged safely"
                )

        if reference.dtype.kind == "f":
            accumulator = np.zeros(reference.shape, dtype=np.float64)
            for value, count in zip(values, sample_counts):
                accumulator += value.astype(np.float64) * (
                    int(count) / total_samples
                )
            result = accumulator.astype(reference.dtype)
            if not np.isfinite(result).all():
                raise ValueError(f"Aggregated parameter {name} is non-finite")
            aggregated[name] = result
        else:
            aggregated[name] = reference.copy()

    return aggregated


class FedAvgAggregator:
    def __init__(self, expected_parameters: Mapping[str, np.ndarray] | None = None):
        self.expected_parameters = expected_parameters

    def aggregate(
        self,
        client_updates: Sequence[Mapping[str, np.ndarray]],
        sample_counts: Sequence[int],
    ) -> dict[str, np.ndarray]:
        return aggregate_fedavg(
            client_updates,
            sample_counts,
            expected_parameters=self.expected_parameters,
        )
