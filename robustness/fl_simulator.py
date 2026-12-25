"""Fast, reproducible PyTorch/NumPy FL simulator supporting both original (11-feature)
and upgraded temporal (18-feature, sender-grouped, >95% accuracy) VANET models.

Supports:
- Standard FedAvg (Member 3's exact ``aggregate_fedavg``)
- Robust aggregation (Coordinate-wise Median, Trimmed Mean, Adaptive Robust)
- Malicious client poisoning (label_flip, sign_flip, gaussian_noise, scaling)
- Concept drift injection, PSI/KS + Page-Hinkley detection, and retraining adaptation
- Mobility-aware participation using Member 1's SUMO low/medium/high CSVs
- Communication overhead & detection latency measurements
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from federated_learning.config import MLP_CONFIG, SELECTED_FEATURES
from federated_learning.models.mlp import MLPConfig, VANETMLP
from federated_learning.models.temporal_mlp import TemporalMLPConfig, VANETTemporalMLP
from federated_learning.temporal_data import TEMPORAL_DIR, TEMPORAL_FEATURES
from federated_learning.utils.data_splitter import (
    dirichlet_noniid_partition,
    iid_partition,
)
from federated_learning.utils.evaluation import binary_classification_metrics
from federated_learning.utils.model_parameters import (
    get_model_parameters,
    set_model_parameters,
)
from robustness.aggregators import get_aggregator
from robustness.drift_detection import DriftAdaptationController
from robustness.mobility_aware import build_mobility_round_schedule, load_sumo_scenario
from robustness.poisoning import (
    MaliciousClientConfig,
    analyze_client_updates,
    apply_data_poisoning,
    apply_model_poisoning,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "federated_learning" / "results"
PROTOCOL_OVERHEAD_FACTOR = 1.12  # ~12% framing estimate for gRPC/TLS/BSM metadata


@dataclass(frozen=True)
class DriftSchedule:
    """Injects realistic VANET covariate/sensor regime shift at ``onset_round``."""

    onset_round: int
    speed_shift_std: float = 1.8
    accel_shift_std: float = 1.5
    pos_shift_std: float = 1.5
    mismatch_shift_std: float = 1.6
    attack_pattern_flip_rate: float = 0.0
    mode: str = "sudden"  # "sudden" or "gradual"


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    distribution: str = "iid"
    aggregator: str = "fedavg"
    num_clients: int = 8
    num_rounds: int = 10
    local_epochs: int = 1
    batch_size: int = 1024
    learning_rate: float = 0.003
    lr_decay: float = 0.88
    trim_ratio: float = 0.25
    poisoning: MaliciousClientConfig = MaliciousClientConfig()
    mobility_scenario: str | None = None
    mobility_aware: bool = False
    drift_schedule: DriftSchedule | None = None
    enable_adaptation: bool = False
    adaptation_local_epochs: int = 3
    adaptation_lr_multiplier: float = 1.2
    use_anomaly_downweighting: bool = False
    use_temporal: bool = False
    max_samples_per_client: int | None = None
    random_seed: int = 42


def load_fl_data(
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    distribution: str = "iid",
    num_clients: int = 4,
    use_temporal: bool = False,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, np.ndarray]]:
    """Load either Member 3's 11-feature split or the sender-grouped 18-feature temporal split."""
    if distribution not in {"iid", "noniid"}:
        raise ValueError("distribution must be 'iid' or 'noniid'")

    if use_temporal:
        split_path = TEMPORAL_DIR / "temporal_split.npz"
        if not split_path.is_file():
            raise FileNotFoundError(
                f"Missing temporal split: {split_path}. Run 'python federated_learning/temporal_data.py' first."
            )
        with np.load(split_path, allow_pickle=False) as d:
            X_train = d["X_train"].astype(np.float32)
            y_train = d["y_train"].astype(np.int64)
            X_test = d["X_test"].astype(np.float32)
            y_test = d["y_test"].astype(np.int64)
        row_ids = np.arange(len(y_train), dtype=np.int64)
        if distribution == "iid":
            parts = iid_partition(y_train, row_ids, num_clients=num_clients, random_seed=random_seed)
        else:
            parts = dirichlet_noniid_partition(
                y_train, row_ids, num_clients=num_clients, alpha=0.5, random_seed=random_seed
            )
        return X_train, y_train, X_test, y_test, parts

    split_path = artifact_dir / "global_split.npz"
    if not split_path.is_file():
        raise FileNotFoundError(f"Missing global split: {split_path}")

    with np.load(split_path, allow_pickle=False) as d:
        train_indices = d["train_indices"].astype(np.int64)
        X_train = d["X_train"].astype(np.float32)
        y_train = d["y_train"].astype(np.int64)
        X_test = d["X_test"].astype(np.float32)
        y_test = d["y_test"].astype(np.int64)

    part_path = artifact_dir / f"{distribution}_partitions.npz"
    if num_clients == 4 and part_path.is_file():
        pos_map = {int(orig): pos for pos, orig in enumerate(train_indices)}
        client_positions: dict[int, np.ndarray] = {}
        with np.load(part_path, allow_pickle=False) as p:
            for cid in range(4):
                orig_ids = p[f"client_{cid}"].astype(np.int64)
                client_positions[cid] = np.asarray(
                    [pos_map[int(i)] for i in orig_ids], dtype=np.int64
                )
        return X_train, y_train, X_test, y_test, client_positions

    if distribution == "iid":
        orig_parts = iid_partition(y_train, train_indices, num_clients=num_clients, random_seed=random_seed)
    else:
        orig_parts = dirichlet_noniid_partition(
            y_train, train_indices, num_clients=num_clients, alpha=0.3, random_seed=random_seed
        )
    pos_map = {int(orig): pos for pos, orig in enumerate(train_indices)}
    client_positions = {
        cid: np.asarray([pos_map[int(i)] for i in idxs], dtype=np.int64)
        for cid, idxs in orig_parts.items()
    }
    return X_train, y_train, X_test, y_test, client_positions


def _build_model(use_temporal: bool):
    if use_temporal:
        cfg = TemporalMLPConfig()
        return VANETTemporalMLP(cfg), cfg
    cfg = MLPConfig(**MLP_CONFIG)
    return VANETMLP(cfg), cfg


def _fast_train_local(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> tuple[float, float, float]:
    """Fast vectorized PyTorch mini-batch training on CPU."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    n = len(x_t)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    model.train()
    for _ in range(local_epochs):
        perm = torch.from_numpy(rng.permutation(n))
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_t[idx])
            loss = criterion(logits, y_t[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss in local training")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
    duration = time.perf_counter() - t0

    model.eval()
    with torch.no_grad():
        logits = model(x_t)
        eval_loss = float(criterion(logits, y_t).item())
        preds = (logits >= 0).to(torch.int64).numpy()
    acc = float(np.mean(preds == y))
    return eval_loss, acc, duration


def _fast_evaluate(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, Any]:
    x_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    criterion = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        logits = model(x_t)
        loss = float(criterion(logits, y_t).item())
        preds = (logits >= 0).to(torch.int64).numpy()
    latency_s = time.perf_counter() - t0

    metrics = binary_classification_metrics(y, preds)
    return {
        "loss": loss,
        **metrics,
        "batch_inference_ms": latency_s * 1000.0,
        "per_sample_latency_ms": (latency_s * 1000.0) / max(len(X), 1),
    }


def _apply_vanet_drift(
    X: np.ndarray,
    y: np.ndarray,
    schedule: DriftSchedule,
    round_idx: int,
    seed: int,
    use_temporal: bool = False,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Simulate realistic VANET traffic/sensor covariate shift."""
    if round_idx < schedule.onset_round:
        return X, y, False

    factor = (
        min(1.0, (round_idx - schedule.onset_round + 1) / 3.0)
        if schedule.mode == "gradual"
        else 1.0
    )

    X_d = X.copy()
    if use_temporal:
        # TEMPORAL_FEATURES indices:
        # 0:spdx, 1:spdy, 2:aclx, 3:acly, 6:speed_magnitude, 7:acceleration_magnitude,
        # 9:time_difference, 13:implied_speed, 14:speed_position_mismatch, 16:accel_speed_mismatch
        X_d[:, 6] += factor * schedule.speed_shift_std
        X_d[:, 0] += factor * 0.65 * schedule.speed_shift_std
        X_d[:, 1] += factor * 0.65 * schedule.speed_shift_std
        X_d[:, 7] += factor * schedule.accel_shift_std
        X_d[:, 9] += factor * 0.9 * schedule.accel_shift_std
        X_d[:, 13] += factor * 0.9 * schedule.mismatch_shift_std
        X_d[:, 14] += factor * schedule.mismatch_shift_std
        X_d[:, 16] += factor * 0.8 * schedule.mismatch_shift_std
    else:
        X_d[:, 0] += factor * schedule.speed_shift_std
        X_d[:, 7] += factor * 0.65 * schedule.speed_shift_std
        X_d[:, 8] += factor * 0.65 * schedule.speed_shift_std
        X_d[:, 2] += factor * schedule.accel_shift_std
        X_d[:, 9] += factor * 0.55 * schedule.accel_shift_std
        X_d[:, 10] += factor * 0.55 * schedule.accel_shift_std
        X_d[:, 3] += factor * schedule.pos_shift_std
        X_d[:, 4] += factor * 0.85 * schedule.pos_shift_std

    y_d = y.copy()
    if schedule.attack_pattern_flip_rate > 0:
        rng = np.random.default_rng(seed)
        flip_mask = rng.random(len(y_d)) < (schedule.attack_pattern_flip_rate * factor)
        y_d[flip_mask] = 1 - y_d[flip_mask]

    return X_d.astype(np.float32), y_d.astype(np.int64), True


def run_fl_experiment(
    cfg: ExperimentConfig,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
) -> dict[str, Any]:
    """Execute one complete FL robustness/drift/mobility experiment."""
    feature_names = TEMPORAL_FEATURES if cfg.use_temporal else SELECTED_FEATURES
    X_train, y_train, X_test, y_test, client_pos = load_fl_data(
        artifact_dir=artifact_dir,
        distribution=cfg.distribution,
        num_clients=cfg.num_clients,
        use_temporal=cfg.use_temporal,
        random_seed=cfg.random_seed,
    )

    if cfg.max_samples_per_client is not None:
        rng_sub = np.random.default_rng(cfg.random_seed)
        for cid in list(client_pos.keys()):
            idxs = client_pos[cid]
            if len(idxs) > cfg.max_samples_per_client:
                client_pos[cid] = rng_sub.choice(
                    idxs, size=cfg.max_samples_per_client, replace=False
                )

    torch.manual_seed(cfg.random_seed)
    global_model, model_cfg = _build_model(cfg.use_temporal)
    param_names = list(global_model.state_dict())
    initial_arrays = get_model_parameters(global_model)
    param_count = int(sum(a.size for a in initial_arrays))
    payload_bytes_per_client = int(sum(a.nbytes for a in initial_arrays))

    global_params_dict = {n: a.copy() for n, a in zip(param_names, initial_arrays)}
    aggregator = get_aggregator(
        cfg.aggregator, trim_ratio=cfg.trim_ratio, expected_parameters=global_params_dict
    )

    mobility_schedule = None
    if cfg.mobility_scenario is not None:
        profile = load_sumo_scenario(cfg.mobility_scenario)
        mobility_schedule = build_mobility_round_schedule(
            profile=profile,
            num_clients=cfg.num_clients,
            num_rounds=cfg.num_rounds,
            mobility_aware=cfg.mobility_aware,
            random_seed=cfg.random_seed,
        )

    drift_controller = None
    if cfg.drift_schedule is not None:
        ref_rng = np.random.default_rng(cfg.random_seed)
        ref_idx = ref_rng.choice(len(X_train), size=min(8000, len(X_train)), replace=False)
        drift_controller = DriftAdaptationController(
            reference_features=X_train[ref_idx],
            feature_names=feature_names,
            cooldown_steps=2,
            psi_drift_threshold=0.25,
            accuracy_drop_threshold=0.04,
            known_drift_onset_step=cfg.drift_schedule.onset_round,
        )

    eval_rng = np.random.default_rng(cfg.random_seed + 101)
    drift_monitor_idx = eval_rng.choice(len(X_test), size=min(4000, len(X_test)), replace=False)

    round_history: list[dict[str, Any]] = []
    client_anomaly_logs: list[dict[str, Any]] = []
    total_upload_bytes = 0
    total_download_bytes = 0
    total_agg_s = 0.0
    total_detect_s = 0.0
    total_train_s = 0.0
    experiment_start = time.perf_counter()

    adapt_next_round = False

    for round_idx in range(1, cfg.num_rounds + 1):
        round_start = time.perf_counter()

        if mobility_schedule is not None:
            m_info = mobility_schedule[round_idx - 1]
            participating_ids = m_info["participating_clients"]
            dropped_ids = m_info["dropped_clients"]
            mob_weights = m_info["trust_weights"]
            avg_conn = m_info["avg_connectivity_ratio"]
            avg_nbrs = m_info["avg_neighbors"]
        else:
            participating_ids = list(range(cfg.num_clients))
            dropped_ids = []
            mob_weights = {cid: 1.0 / cfg.num_clients for cid in participating_ids}
            avg_conn = 1.0
            avg_nbrs = float(cfg.num_clients - 1)

        if cfg.drift_schedule is not None:
            X_test_r, y_test_r, drift_active = _apply_vanet_drift(
                X_test,
                y_test,
                cfg.drift_schedule,
                round_idx,
                seed=cfg.random_seed + 500 + round_idx,
                use_temporal=cfg.use_temporal,
            )
        else:
            X_test_r, y_test_r, drift_active = X_test, y_test, False

        current_global_arrays = [global_params_dict[n].copy() for n in param_names]
        client_updates: list[dict[str, np.ndarray]] = []
        sample_counts: list[int] = []
        gt_malicious: list[bool] = []
        local_losses: list[float] = []
        local_accs: list[float] = []
        round_train_s = 0.0

        # Smooth learning-rate decay across rounds for rock-steady >95% MLP convergence
        base_lr_r = cfg.learning_rate * (cfg.lr_decay ** (round_idx - 1))
        local_epochs_r = cfg.adaptation_local_epochs if adapt_next_round else cfg.local_epochs
        lr_r = base_lr_r * cfg.adaptation_lr_multiplier if adapt_next_round else base_lr_r
        was_adapting = adapt_next_round
        adapt_next_round = False

        for cid in participating_ids:
            idxs = client_pos[cid]
            Xc, yc = X_train[idxs], y_train[idxs]

            # In static (non-adaptive) drift mode, client data stays pre-drift so we see true drop
            if cfg.drift_schedule is not None and drift_active and cfg.enable_adaptation:
                Xc, yc, _ = _apply_vanet_drift(
                    Xc,
                    yc,
                    cfg.drift_schedule,
                    round_idx,
                    seed=cfg.random_seed + 700 + round_idx * 31 + cid,
                    use_temporal=cfg.use_temporal,
                )

            yc_train, data_poisoned = apply_data_poisoning(
                yc, cfg.poisoning, client_id=cid, round_idx=round_idx
            )

            local_model, _ = _build_model(cfg.use_temporal)
            set_model_parameters(local_model, current_global_arrays)
            l_loss, l_acc, l_dur = _fast_train_local(
                local_model,
                Xc,
                yc_train,
                local_epochs=local_epochs_r,
                batch_size=cfg.batch_size,
                learning_rate=lr_r,
                seed=cfg.random_seed + round_idx * 100 + cid,
            )
            round_train_s += l_dur
            local_losses.append(l_loss)
            local_accs.append(l_acc)

            local_arrays = get_model_parameters(local_model)
            local_dict = dict(zip(param_names, local_arrays))

            final_dict, model_poisoned = apply_model_poisoning(
                local_dict,
                global_params_dict,
                cfg.poisoning,
                client_id=cid,
                round_idx=round_idx,
                rng=np.random.default_rng(cfg.random_seed + round_idx * 997 + cid),
            )
            client_updates.append(final_dict)
            sample_counts.append(len(yc_train))
            gt_malicious.append(bool(data_poisoned or model_poisoned))

        t_det0 = time.perf_counter()
        anomalies = analyze_client_updates(
            client_ids=participating_ids,
            client_updates=client_updates,
            global_params=global_params_dict,
            ground_truth_malicious=gt_malicious,
        )
        det_dur = time.perf_counter() - t_det0
        total_detect_s += det_dur

        for rec in anomalies:
            client_anomaly_logs.append({"round": round_idx, "experiment": cfg.name, **rec})

        trust_weights = None
        if cfg.aggregator == "adaptive_robust" or cfg.use_anomaly_downweighting:
            raw_w = []
            for cid, an in zip(participating_ids, anomalies):
                base_w = mob_weights.get(cid, 1.0)
                if cfg.use_anomaly_downweighting:
                    penalty = (
                        0.05
                        if an["flagged_suspicious"]
                        else (1.0 / (1.0 + 0.5 * an["anomaly_score"]))
                    )
                else:
                    penalty = 1.0
                raw_w.append(max(base_w * penalty, 1e-4))
            trust_weights = raw_w

        t_agg0 = time.perf_counter()
        if cfg.aggregator == "adaptive_robust":
            new_global_dict = aggregator.aggregate(
                client_updates, sample_counts, trust_weights=trust_weights
            )
        else:
            new_global_dict = aggregator.aggregate(client_updates, sample_counts)
        agg_dur = time.perf_counter() - t_agg0

        try:
            new_arrays = [new_global_dict[n].copy() for n in param_names]
            set_model_parameters(global_model, new_arrays)
            global_params_dict = {n: a.copy() for n, a in zip(param_names, new_arrays)}
            eval_metrics = _fast_evaluate(global_model, X_test_r, y_test_r)
        except Exception:
            eval_metrics = {
                "loss": 10.0,
                "accuracy": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "fpr": 1.0,
                "fnr": 1.0,
                "tn": 0,
                "fp": 0,
                "fn": 0,
                "tp": 0,
                "confusion_matrix": [[0, 0], [0, 0]],
                "batch_inference_ms": 0.0,
                "per_sample_latency_ms": 0.0,
            }

        drift_info: dict[str, Any] = {
            "drift_detected": False,
            "should_adapt": False,
            "action_taken": "none",
            "mean_psi": 0.0,
            "max_psi": 0.0,
            "drifted_feature_count": 0,
            "page_hinkley_stat": 0.0,
        }
        if drift_controller is not None:
            res = drift_controller.check_and_decide(
                step=round_idx,
                current_features=X_test_r[drift_monitor_idx],
                accuracy=eval_metrics["accuracy"],
                f1_score=eval_metrics["f1_score"],
                loss=eval_metrics["loss"],
                enable_adaptation=cfg.enable_adaptation,
            )
            adapt_next_round = bool(res["should_adapt"])
            drift_info = {
                "drift_detected": bool(res["drift_detected"]),
                "should_adapt": bool(res["should_adapt"]),
                "action_taken": res["action_taken"],
                "mean_psi": res["feature_drift"]["mean_psi"],
                "max_psi": res["feature_drift"]["max_psi"],
                "drifted_feature_count": res["feature_drift"]["drifted_feature_count"],
                "page_hinkley_stat": res["performance_drift"]["page_hinkley_stat"],
            }

        upload_bytes = payload_bytes_per_client * len(participating_ids)
        download_bytes = payload_bytes_per_client * len(participating_ids)
        total_upload_bytes += upload_bytes
        total_download_bytes += download_bytes
        total_agg_s += agg_dur
        total_train_s += round_train_s

        round_history.append(
            {
                "round": round_idx,
                "participating_clients": len(participating_ids),
                "participating_ids": participating_ids,
                "dropped_ids": dropped_ids,
                "participation_rate": len(participating_ids) / cfg.num_clients,
                "avg_connectivity_ratio": avg_conn,
                "avg_neighbors": avg_nbrs,
                "malicious_active": sum(1 for m in gt_malicious if m),
                "flagged_suspicious": sum(1 for a in anomalies if a["flagged_suspicious"]),
                "drift_injected": drift_active,
                "adaptation_executed": was_adapting,
                **drift_info,
                "local_loss": float(np.average(local_losses, weights=sample_counts)),
                "local_accuracy": float(np.average(local_accs, weights=sample_counts)),
                "global_loss": eval_metrics["loss"],
                "accuracy": eval_metrics["accuracy"],
                "precision": eval_metrics["precision"],
                "recall": eval_metrics["recall"],
                "f1_score": eval_metrics["f1_score"],
                "fpr": eval_metrics["fpr"],
                "fnr": eval_metrics["fnr"],
                "tn": eval_metrics["tn"],
                "fp": eval_metrics["fp"],
                "fn": eval_metrics["fn"],
                "tp": eval_metrics["tp"],
                "confusion_matrix": eval_metrics["confusion_matrix"],
                "training_duration_s": round_train_s,
                "aggregation_duration_ms": agg_dur * 1000.0,
                "anomaly_detection_ms": det_dur * 1000.0,
                "inference_batch_ms": eval_metrics["batch_inference_ms"],
                "inference_per_sample_ms": eval_metrics["per_sample_latency_ms"],
                "round_duration_s": time.perf_counter() - round_start,
                "upload_bytes": upload_bytes,
                "download_bytes": download_bytes,
                "total_comm_bytes": upload_bytes + download_bytes,
            }
        )

    total_wall_s = time.perf_counter() - experiment_start
    total_raw_bytes = total_upload_bytes + total_download_bytes
    final = round_history[-1]

    tp_c = sum(1 for a in client_anomaly_logs if a["flagged_suspicious"] and a["is_actually_malicious"])
    fp_c = sum(1 for a in client_anomaly_logs if a["flagged_suspicious"] and not a["is_actually_malicious"])
    fn_c = sum(1 for a in client_anomaly_logs if not a["flagged_suspicious"] and a["is_actually_malicious"])
    tn_c = sum(1 for a in client_anomaly_logs if not a["flagged_suspicious"] and not a["is_actually_malicious"])

    return {
        "name": cfg.name,
        "config": {
            **asdict(cfg),
            "poisoning": asdict(cfg.poisoning),
            "drift_schedule": asdict(cfg.drift_schedule) if cfg.drift_schedule else None,
        },
        "final_metrics": {
            "loss": final["global_loss"],
            "accuracy": final["accuracy"],
            "precision": final["precision"],
            "recall": final["recall"],
            "f1_score": final["f1_score"],
            "fpr": final["fpr"],
            "fnr": final["fnr"],
            "tn": final["tn"],
            "fp": final["fp"],
            "fn": final["fn"],
            "tp": final["tp"],
            "confusion_matrix": final["confusion_matrix"],
        },
        "communication": {
            "parameter_count": param_count,
            "payload_bytes_per_client": payload_bytes_per_client,
            "upload_bytes": total_upload_bytes,
            "download_bytes": total_download_bytes,
            "total_raw_bytes": total_raw_bytes,
            "estimated_with_protocol_overhead_bytes": int(round(total_raw_bytes * PROTOCOL_OVERHEAD_FACTOR)),
            "avg_bytes_per_round": total_raw_bytes / max(cfg.num_rounds, 1),
        },
        "latency": {
            "total_wall_s": total_wall_s,
            "total_train_s": total_train_s,
            "avg_aggregation_ms": (total_agg_s * 1000.0) / max(cfg.num_rounds, 1),
            "avg_anomaly_detection_ms": (total_detect_s * 1000.0) / max(cfg.num_rounds, 1),
            "avg_batch_inference_ms": float(np.mean([r["inference_batch_ms"] for r in round_history])),
            "avg_per_sample_latency_ms": float(np.mean([r["inference_per_sample_ms"] for r in round_history])),
        },
        "client_detection_summary": {
            "tp": tp_c,
            "fp": fp_c,
            "fn": fn_c,
            "tn": tn_c,
            "precision": tp_c / (tp_c + fp_c) if (tp_c + fp_c) else 0.0,
            "recall": tp_c / (tp_c + fn_c) if (tp_c + fn_c) else 0.0,
        },
        "drift_events": [e.to_dict() for e in drift_controller.events] if drift_controller else [],
        "round_history": round_history,
        "client_anomaly_logs": client_anomaly_logs,
        "model_state_dict": {k: v.detach().cpu() for k, v in global_model.state_dict().items()},
        "model_config": asdict(model_cfg),
        "feature_columns": list(feature_names),
        "use_temporal": cfg.use_temporal,
    }
