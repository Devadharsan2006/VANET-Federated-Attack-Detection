"""Model and data poisoning attack simulators plus client update anomaly scoring."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


ATTACK_TYPES = (
    "none",
    "label_flip",
    "sign_flip",
    "gaussian_noise",
    "scaling",
)


@dataclass(frozen=True)
class MaliciousClientConfig:
    """Configuration for simulating malicious FL clients in a training round."""

    malicious_client_ids: tuple[int, ...] = ()
    attack_type: str = "none"
    intensity: float = 5.0
    noise_std: float = 0.5
    start_round: int = 1
    end_round: int | None = None

    def __post_init__(self) -> None:
        if self.attack_type not in ATTACK_TYPES:
            raise ValueError(
                f"attack_type must be one of {ATTACK_TYPES}; got {self.attack_type!r}"
            )
        if self.intensity <= 0:
            raise ValueError("intensity must be positive")
        if self.noise_std < 0:
            raise ValueError("noise_std cannot be negative")
        if self.start_round < 1:
            raise ValueError("start_round must be >= 1")
        if self.end_round is not None and self.end_round < self.start_round:
            raise ValueError("end_round must be >= start_round")

    def is_malicious(self, client_id: int, round_idx: int) -> bool:
        if self.attack_type == "none" or client_id not in self.malicious_client_ids:
            return False
        if round_idx < self.start_round:
            return False
        if self.end_round is not None and round_idx > self.end_round:
            return False
        return True


def apply_data_poisoning(
    labels: np.ndarray,
    config: MaliciousClientConfig,
    client_id: int,
    round_idx: int,
) -> tuple[np.ndarray, bool]:
    """Apply label-flipping data poisoning before local training when active."""
    y = np.asarray(labels, dtype=np.int64)
    if config.attack_type == "label_flip" and config.is_malicious(client_id, round_idx):
        return (1 - y).astype(np.int64), True
    return y, False


def apply_model_poisoning(
    local_params: Mapping[str, np.ndarray],
    global_params: Mapping[str, np.ndarray],
    config: MaliciousClientConfig,
    client_id: int,
    round_idx: int,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, np.ndarray], bool]:
    """Apply Byzantine model poisoning to a client's parameter update.

    Supported model poisoning modes:
    - ``sign_flip``: returns ``w_global - intensity * (w_local - w_global)``.
    - ``gaussian_noise``: adds ``N(0, (noise_std * intensity)^2)`` to each tensor.
    - ``scaling``: model replacement ``w_global + intensity * (w_local - w_global)``.
    """
    if (
        config.attack_type in {"none", "label_flip"}
        or not config.is_malicious(client_id, round_idx)
    ):
        return {k: v.copy() for k, v in local_params.items()}, False

    if list(local_params) != list(global_params):
        raise ValueError("local_params and global_params keys/order must match")

    generator = rng or np.random.default_rng(42 + round_idx * 997 + client_id)
    poisoned: dict[str, np.ndarray] = {}

    for name, w_local in local_params.items():
        w_global = global_params[name]
        if w_local.dtype.kind != "f":
            poisoned[name] = w_local.copy()
            continue

        delta = w_local.astype(np.float64) - w_global.astype(np.float64)
        if config.attack_type == "sign_flip":
            updated = w_global.astype(np.float64) - config.intensity * delta
        elif config.attack_type == "scaling":
            updated = w_global.astype(np.float64) + config.intensity * delta
        elif config.attack_type == "gaussian_noise":
            sigma = config.noise_std * config.intensity
            noise = generator.normal(loc=0.0, scale=sigma, size=w_local.shape)
            updated = w_local.astype(np.float64) + noise
        else:
            raise ValueError(f"Unsupported model poisoning attack: {config.attack_type}")

        poisoned[name] = updated.astype(w_local.dtype)

    return poisoned, True


def _flatten_deltas(
    client_updates: Sequence[Mapping[str, np.ndarray]],
    global_params: Mapping[str, np.ndarray],
) -> np.ndarray:
    names = list(global_params)
    rows = []
    for update in client_updates:
        parts = [
            (update[n].astype(np.float64) - global_params[n].astype(np.float64)).ravel()
            for n in names
            if global_params[n].dtype.kind == "f"
        ]
        rows.append(np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64))
    return np.vstack(rows)


def analyze_client_updates(
    client_ids: Sequence[int],
    client_updates: Sequence[Mapping[str, np.ndarray]],
    global_params: Mapping[str, np.ndarray],
    ground_truth_malicious: Sequence[bool] | None = None,
    z_threshold: float = 2.5,
    cosine_threshold: float = 0.0,
) -> list[dict[str, Any]]:
    """Compute per-client update anomaly statistics relative to the coordinate median.

    Flags a client as suspicious when either its update L2 norm is a strong positive
    outlier (modified z-score > ``z_threshold``) or its cosine similarity to the
    median update falls below ``cosine_threshold``.
    """
    if len(client_ids) != len(client_updates):
        raise ValueError("client_ids and client_updates must have equal length")
    if not client_updates:
        return []

    deltas = _flatten_deltas(client_updates, global_params)
    norms = np.linalg.norm(deltas, axis=1)
    median_delta = np.median(deltas, axis=0)
    median_norm = float(np.linalg.norm(median_delta))

    # Pairwise distance from coordinate median update
    dists = np.linalg.norm(deltas - median_delta[None, :], axis=1)
    med_dist = float(np.median(dists))
    mad_dist = float(np.median(np.abs(dists - med_dist)))
    dist_scale = 1.4826 * mad_dist if mad_dist > 1e-12 else (float(np.std(dists)) + 1e-12)

    med_norm = float(np.median(norms))
    mad_norm = float(np.median(np.abs(norms - med_norm)))
    norm_scale = 1.4826 * mad_norm if mad_norm > 1e-12 else (float(np.std(norms)) + 1e-12)

    records: list[dict[str, Any]] = []
    for idx, cid in enumerate(client_ids):
        denom = norms[idx] * median_norm
        cos_sim = float(np.dot(deltas[idx], median_delta) / denom) if denom > 1e-12 else 0.0
        norm_z = float((norms[idx] - med_norm) / norm_scale) if norm_scale > 1e-12 else 0.0
        dist_z = float((dists[idx] - med_dist) / dist_scale) if dist_scale > 1e-12 else 0.0

        # Flag if norm/distance outlier OR direction opposes consensus
        flagged_direction = cos_sim < cosine_threshold and norms[idx] > 1e-9 and median_norm > 1e-9
        flagged_magnitude = (norm_z > z_threshold) or (dist_z > z_threshold)
        suspicious = bool(len(client_ids) >= 3 and (flagged_direction or flagged_magnitude))

        # Normalized anomaly score (higher = more suspicious)
        score = max(norm_z, dist_z, 0.0) + max(0.0, -cos_sim) * 3.0
        record: dict[str, Any] = {
            "client_id": int(cid),
            "update_l2_norm": float(norms[idx]),
            "distance_to_median": float(dists[idx]),
            "cosine_similarity_to_median": cos_sim,
            "norm_z_score": norm_z,
            "distance_z_score": dist_z,
            "anomaly_score": float(score),
            "flagged_suspicious": suspicious,
            "flag_reason": (
                "opposite_direction"
                if flagged_direction and suspicious
                else ("magnitude_outlier" if flagged_magnitude and suspicious else "none")
            ),
        }
        if ground_truth_malicious is not None:
            record["is_actually_malicious"] = bool(ground_truth_malicious[idx])
        records.append(record)

    return records
