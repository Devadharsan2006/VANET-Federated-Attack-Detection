"""Robust federated aggregation strategies extending Member 3's FedAvg."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from federated_learning.server.fedavg import FedAvgAggregator, aggregate_fedavg


def _validate_updates(
    client_updates: Sequence[Mapping[str, np.ndarray]],
    sample_counts: Sequence[int],
    expected_parameters: Mapping[str, np.ndarray] | None = None,
) -> list[str]:
    if not client_updates:
        raise ValueError("At least one client update is required")
    if len(client_updates) != len(sample_counts):
        raise ValueError("Each client update must have one sample count")

    for count in sample_counts:
        if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
            raise TypeError("Client sample counts must be positive integers")
        if count <= 0:
            raise ValueError("Client sample counts must be positive integers")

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

    for name in parameter_names:
        reference = client_updates[0][name]
        if not isinstance(reference, np.ndarray):
            raise TypeError(f"Parameter {name} must be a NumPy array")
        if reference.dtype.kind not in "fiub":
            raise TypeError(f"Parameter {name} must have a numeric dtype")
        if expected_parameters is not None:
            expected = expected_parameters[name]
            if reference.shape != expected.shape or reference.dtype != expected.dtype:
                raise ValueError(
                    f"Parameter {name} does not match the global model shape/dtype"
                )
        for client_id, update in enumerate(client_updates):
            value = update[name]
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
                    f"Non-floating buffer {name} differs between clients"
                )

    return parameter_names


def aggregate_coordinate_median(
    client_updates: Sequence[Mapping[str, np.ndarray]],
    sample_counts: Sequence[int],
    expected_parameters: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Aggregate client parameters using coordinate-wise median (Yin et al., 2018).

    Resistant to up to floor((n - 1) / 2) Byzantine clients sending arbitrarily
    large or sign-flipped updates on any coordinate.
    """
    parameter_names = _validate_updates(
        client_updates, sample_counts, expected_parameters
    )
    aggregated: dict[str, np.ndarray] = {}

    for name in parameter_names:
        reference = client_updates[0][name]
        if reference.dtype.kind == "f":
            stacked = np.stack(
                [update[name].astype(np.float64) for update in client_updates],
                axis=0,
            )
            result = np.median(stacked, axis=0).astype(reference.dtype)
            if not np.isfinite(result).all():
                raise ValueError(f"Median parameter {name} is non-finite")
            aggregated[name] = result
        else:
            aggregated[name] = reference.copy()

    return aggregated


def aggregate_trimmed_mean(
    client_updates: Sequence[Mapping[str, np.ndarray]],
    sample_counts: Sequence[int],
    trim_ratio: float = 0.25,
    expected_parameters: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Aggregate client parameters using coordinate-wise trimmed mean (Yin et al., 2018).

    Removes the ``k = int(trim_ratio * n)`` smallest and ``k`` largest values
    along each parameter coordinate before averaging the remaining ``n - 2k`` values.
    Falls back cleanly to coordinate-wise median if ``2 * k >= n``.
    """
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError("trim_ratio must be in [0.0, 0.5)")

    parameter_names = _validate_updates(
        client_updates, sample_counts, expected_parameters
    )
    n_clients = len(client_updates)
    trim_k = int(np.floor(trim_ratio * n_clients))
    if trim_k > 0 and 2 * trim_k >= n_clients:
        return aggregate_coordinate_median(
            client_updates, sample_counts, expected_parameters
        )

    aggregated: dict[str, np.ndarray] = {}
    for name in parameter_names:
        reference = client_updates[0][name]
        if reference.dtype.kind == "f":
            stacked = np.stack(
                [update[name].astype(np.float64) for update in client_updates],
                axis=0,
            )
            sorted_vals = np.sort(stacked, axis=0)
            trimmed = sorted_vals[trim_k : n_clients - trim_k] if trim_k > 0 else sorted_vals
            result = np.mean(trimmed, axis=0).astype(reference.dtype)
            if not np.isfinite(result).all():
                raise ValueError(f"Trimmed-mean parameter {name} is non-finite")
            aggregated[name] = result
        else:
            aggregated[name] = reference.copy()

    return aggregated


def aggregate_weighted_trimmed_mean(
    client_updates: Sequence[Mapping[str, np.ndarray]],
    sample_counts: Sequence[int],
    trust_weights: Sequence[float] | None = None,
    trim_ratio: float = 0.25,
    expected_parameters: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Coordinate-wise trimmed mean weighted by mobility/reliability trust scores.

    Values outside the trimmed band receive zero weight; surviving entries are
    averaged with weights proportional to ``trust_weights`` (or uniform if omitted).
    """
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError("trim_ratio must be in [0.0, 0.5)")

    parameter_names = _validate_updates(
        client_updates, sample_counts, expected_parameters
    )
    n_clients = len(client_updates)
    if trust_weights is None:
        weights = np.ones(n_clients, dtype=np.float64)
    else:
        if len(trust_weights) != n_clients:
            raise ValueError("trust_weights must align with client_updates")
        weights = np.asarray(trust_weights, dtype=np.float64)
        if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError("trust_weights must be finite, non-negative, and sum > 0")

    trim_k = int(np.floor(trim_ratio * n_clients))
    if trim_k > 0 and 2 * trim_k >= n_clients:
        return aggregate_coordinate_median(
            client_updates, sample_counts, expected_parameters
        )

    aggregated: dict[str, np.ndarray] = {}
    for name in parameter_names:
        reference = client_updates[0][name]
        if reference.dtype.kind == "f":
            stacked = np.stack(
                [update[name].astype(np.float64) for update in client_updates],
                axis=0,
            )
            if trim_k == 0:
                norm_w = weights / weights.sum()
                reshaped_w = norm_w.reshape((n_clients,) + (1,) * (stacked.ndim - 1))
                result = np.sum(stacked * reshaped_w, axis=0).astype(reference.dtype)
            else:
                order = np.argsort(stacked, axis=0)
                kept_order = order[trim_k : n_clients - trim_k]
                kept_vals = np.take_along_axis(stacked, kept_order, axis=0)
                kept_weights = weights[kept_order]
                w_sum = np.sum(kept_weights, axis=0)
                safe_sum = np.where(w_sum > 1e-12, w_sum, 1.0)
                result = (np.sum(kept_vals * kept_weights, axis=0) / safe_sum).astype(
                    reference.dtype
                )
            if not np.isfinite(result).all():
                raise ValueError(f"Weighted trimmed-mean parameter {name} is non-finite")
            aggregated[name] = result
        else:
            aggregated[name] = reference.copy()

    return aggregated


class CoordinateMedianAggregator:
    def __init__(self, expected_parameters: Mapping[str, np.ndarray] | None = None):
        self.expected_parameters = expected_parameters

    def aggregate(
        self,
        client_updates: Sequence[Mapping[str, np.ndarray]],
        sample_counts: Sequence[int],
        trust_weights: Sequence[float] | None = None,
    ) -> dict[str, np.ndarray]:
        del trust_weights
        return aggregate_coordinate_median(
            client_updates,
            sample_counts,
            expected_parameters=self.expected_parameters,
        )


class TrimmedMeanAggregator:
    def __init__(
        self,
        trim_ratio: float = 0.25,
        expected_parameters: Mapping[str, np.ndarray] | None = None,
    ):
        self.trim_ratio = trim_ratio
        self.expected_parameters = expected_parameters

    def aggregate(
        self,
        client_updates: Sequence[Mapping[str, np.ndarray]],
        sample_counts: Sequence[int],
        trust_weights: Sequence[float] | None = None,
    ) -> dict[str, np.ndarray]:
        del trust_weights
        return aggregate_trimmed_mean(
            client_updates,
            sample_counts,
            trim_ratio=self.trim_ratio,
            expected_parameters=self.expected_parameters,
        )


class AdaptiveRobustAggregator:
    """Combines Byzantine-robust coordinate trimming with mobility/anomaly trust weights."""

    def __init__(
        self,
        trim_ratio: float = 0.25,
        expected_parameters: Mapping[str, np.ndarray] | None = None,
    ):
        self.trim_ratio = trim_ratio
        self.expected_parameters = expected_parameters

    def aggregate(
        self,
        client_updates: Sequence[Mapping[str, np.ndarray]],
        sample_counts: Sequence[int],
        trust_weights: Sequence[float] | None = None,
    ) -> dict[str, np.ndarray]:
        return aggregate_weighted_trimmed_mean(
            client_updates,
            sample_counts,
            trust_weights=trust_weights,
            trim_ratio=self.trim_ratio,
            expected_parameters=self.expected_parameters,
        )


def get_aggregator(
    name: str,
    trim_ratio: float = 0.25,
    expected_parameters: Mapping[str, np.ndarray] | None = None,
):
    """Factory returning an aggregator instance by canonical name."""
    key = name.lower().strip()
    if key == "fedavg":
        return FedAvgAggregator(expected_parameters=expected_parameters)
    if key in {"median", "coordinate_median"}:
        return CoordinateMedianAggregator(expected_parameters=expected_parameters)
    if key in {"trimmed_mean", "trimmed"}:
        return TrimmedMeanAggregator(
            trim_ratio=trim_ratio, expected_parameters=expected_parameters
        )
    if key in {"adaptive_robust", "mobility_robust"}:
        return AdaptiveRobustAggregator(
            trim_ratio=trim_ratio, expected_parameters=expected_parameters
        )
    raise ValueError(
        f"Unknown aggregator {name!r}. Choose from: fedavg, median, trimmed_mean, adaptive_robust"
    )
