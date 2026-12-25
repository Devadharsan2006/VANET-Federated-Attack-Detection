"""Clean, leak-free, sender-grouped temporal dataset builder for >95% VANET attack detection.

Uses Member 2's engineered temporal features from ``data/processed/temporal_features.csv``
and drops raw map coordinates (``posx``, ``posy``) so trained models generalize cleanly
to unseen road networks including real-time SUMO simulations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEMPORAL_CSV = PROJECT_ROOT / "data" / "processed" / "temporal_features.csv"
TEMPORAL_DIR = PROJECT_ROOT / "federated_learning" / "results" / "temporal"

RAW_BASE_COLS = [
    "spdx",
    "spdy",
    "aclx",
    "acly",
    "hedx",
    "hedy",
    "speed_magnitude",
    "acceleration_magnitude",
    "heading_magnitude",
    "time_difference",
    "speed_change",
    "acceleration_change",
    "position_displacement",
    "implied_speed",
    "speed_position_mismatch",
]

TEMPORAL_FEATURES = RAW_BASE_COLS + [
    "is_first_message",
    "accel_speed_mismatch",
    "speed_ratio",
]

HEAVY_TAIL_FEATURES = [
    "time_difference",
    "speed_change",
    "acceleration_change",
    "position_displacement",
    "implied_speed",
    "speed_position_mismatch",
    "accel_speed_mismatch",
    "speed_ratio",
]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 3 map-independent physics-consistency features from consecutive BSMs."""
    dt = df["time_difference"].to_numpy(dtype=np.float64)
    spd = df["speed_magnitude"].to_numpy(dtype=np.float64)
    spd_chg = df["speed_change"].to_numpy(dtype=np.float64)
    acc = df["acceleration_magnitude"].to_numpy(dtype=np.float64)
    imp = df["implied_speed"].to_numpy(dtype=np.float64)

    has_prev = dt > 1e-6
    is_first = (~has_prev).astype(np.float64)
    safe_dt = np.clip(dt, 0.1, 100.0)
    accel_mismatch = np.where(has_prev, np.abs(spd_chg) / safe_dt - acc, 0.0)
    speed_ratio = np.where(has_prev, imp / (spd + 0.5), 1.0)

    out = df[RAW_BASE_COLS].copy()
    out["is_first_message"] = is_first
    out["accel_speed_mismatch"] = np.clip(accel_mismatch, -1000.0, 1000.0)
    out["speed_ratio"] = np.clip(speed_ratio, 0.0, 1000.0)
    return out[TEMPORAL_FEATURES]


def transform_temporal_matrix(
    raw_matrix: np.ndarray,
    scaler: StandardScaler | None = None,
) -> tuple[np.ndarray, StandardScaler]:
    """Apply signed log1p compression to heavy-tailed columns, then StandardScaler."""
    X = np.asarray(raw_matrix, dtype=np.float64).copy()
    if X.ndim != 2 or X.shape[1] != len(TEMPORAL_FEATURES):
        raise ValueError(f"Expected shape (n, {len(TEMPORAL_FEATURES)}), got {X.shape}")
    for col in HEAVY_TAIL_FEATURES:
        idx = TEMPORAL_FEATURES.index(col)
        X[:, idx] = np.sign(X[:, idx]) * np.log1p(np.abs(X[:, idx]))
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if scaler is None:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled.astype(np.float32), scaler


def build_temporal_artifacts(
    num_senders: int = 5000,
    test_size: float = 0.20,
    random_seed: int = 42,
    output_dir: Path = TEMPORAL_DIR,
) -> dict[str, Any]:
    """Create leak-free sender-grouped train/test arrays & scaler from temporal_features.csv."""
    if not TEMPORAL_CSV.is_file():
        raise FileNotFoundError(f"Missing temporal dataset: {TEMPORAL_CSV}")

    output_dir.mkdir(parents=True, exist_ok=True)
    usecols = ["sender", "Attack", *RAW_BASE_COLS]
    df = pd.read_csv(TEMPORAL_CSV, usecols=usecols)
    df["binary_label"] = (df["Attack"] != "Normal").astype(np.int64)

    all_senders = np.sort(df["sender"].unique())
    rng = np.random.default_rng(random_seed)
    chosen_senders = set(
        rng.choice(all_senders, size=min(num_senders, len(all_senders)), replace=False).tolist()
    )
    sub = df[df["sender"].isin(chosen_senders)].reset_index(drop=True)

    feat_df = add_physics_features(sub)
    X_raw = feat_df.to_numpy(dtype=np.float32)
    y = sub["binary_label"].to_numpy(dtype=np.int64)
    groups = sub["sender"].to_numpy(dtype=np.int64)

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_seed)
    train_idx, test_idx = next(gss.split(X_raw, y, groups))

    # Double-check zero sender overlap
    assert len(set(groups[train_idx].tolist()) & set(groups[test_idx].tolist())) == 0

    X_train_scaled, scaler = transform_temporal_matrix(X_raw[train_idx], scaler=None)
    X_test_scaled, _ = transform_temporal_matrix(X_raw[test_idx], scaler=scaler)

    np.savez(
        output_dir / "temporal_split.npz",
        X_train=X_train_scaled,
        y_train=y[train_idx],
        X_test=X_test_scaled,
        y_test=y[test_idx],
        X_train_raw=X_raw[train_idx],
        X_test_raw=X_raw[test_idx],
        train_senders=groups[train_idx],
        test_senders=groups[test_idx],
    )
    joblib.dump(scaler, output_dir / "temporal_scaler.joblib")

    metadata = {
        "source_csv": str(TEMPORAL_CSV),
        "feature_columns": TEMPORAL_FEATURES,
        "heavy_tail_features": HEAVY_TAIL_FEATURES,
        "num_features": len(TEMPORAL_FEATURES),
        "num_senders_sampled": int(len(chosen_senders)),
        "total_records": int(len(sub)),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "train_senders": int(len(np.unique(groups[train_idx]))),
        "test_senders": int(len(np.unique(groups[test_idx]))),
        "sender_overlap": 0,
        "train_attack_rate": float(y[train_idx].mean()),
        "test_attack_rate": float(y[test_idx].mean()),
        "map_coordinates_excluded": True,
        "random_seed": random_seed,
        "test_size": test_size,
    }
    (output_dir / "temporal_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return metadata


if __name__ == "__main__":
    meta = build_temporal_artifacts()
    print(json.dumps(meta, indent=2))
