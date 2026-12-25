"""Real-time SUMO + TraCI V2V attack detection simulator (18-feature Temporal FL).

Maintains a live per-vehicle previous-BSM buffer to compute the exact same 18
map-independent physics-consistency temporal features used during FL training:
  - speed_position_mismatch, implied_speed, position_displacement
  - speed_change, acceleration_change, time_difference
  - is_first_message, accel_speed_mismatch, speed_ratio
  - spdx, spdy, aclx, acly, hedx, hedy, speed/accel/heading magnitudes

Vehicle colors in SUMO-GUI:
  - Green  (0, 200, 80)   : Normal message correctly classified (TN)
  - Red    (235, 30, 30)  : Attack DETECTED by model (TP) -- alert raised!
  - Orange (255, 140, 0)  : Attack MISSED by model (FN)
  - Yellow (255, 220, 0)  : False alarm on normal vehicle (FP)

Example usage (live GUI):
  python sumo_simulation/realtime_attack_detection.py --mode sumo-gui --scenario medium --delay 0.15
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import sumolib
import torch
import traci

from federated_learning.models.temporal_mlp import TemporalMLPConfig, VANETTemporalMLP
from federated_learning.temporal_data import (
    TEMPORAL_DIR,
    TEMPORAL_FEATURES,
    transform_temporal_matrix,
)
from federated_learning.utils.evaluation import binary_classification_metrics
from robustness.drift_detection import FeatureDriftMonitor


SUMO_DIR = PROJECT_ROOT / "sumo_simulation"
EVAL_DIR = PROJECT_ROOT / "evaluation" / "results"
TEMPORAL_SCALER_PATH = TEMPORAL_DIR / "temporal_scaler.joblib"
TEMPORAL_SPLIT_PATH = TEMPORAL_DIR / "temporal_split.npz"

MODEL_PATHS = {
    "adaptive_fl": EVAL_DIR / "models" / "adaptive_fl.pt",
    "adaptive_fl_sumo": EVAL_DIR / "models" / "adaptive_fl_sumo_adapted.pt",
    "robust_fl": EVAL_DIR / "models" / "robust_fl.pt",
    "fedavg_fl": EVAL_DIR / "models" / "fedavg_fl.pt",
    "centralized_mlp": EVAL_DIR / "models" / "centralized_temporal_mlp.pt",
    "xgb": EVAL_DIR / "models" / "xgb_temporal.joblib",
}

SUMO_ATTACK_TYPES = (
    "position_offset_drift",
    "random_pos_jump",
    "speed_spoofing",
    "sudden_stop_ghost",
    "accel_spoofing",
)

COLOR_TN = (0, 200, 80, 255)      # Green: Normal
COLOR_TP = (235, 30, 30, 255)     # Red: Detected Attack
COLOR_FN = (255, 140, 0, 255)     # Orange: Missed Attack
COLOR_FP = (255, 220, 0, 255)     # Yellow: False Positive


def load_detector(model_name: str):
    if model_name not in MODEL_PATHS:
        raise ValueError(f"model_name must be one of {list(MODEL_PATHS)}")
    path = MODEL_PATHS[model_name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found: {path}. Run 'python evaluation/run_experiments.py' first."
        )
    if model_name == "xgb":
        bundle = joblib.load(path)
        return ("xgb", bundle["model"], None, bundle["features"])
    if not TEMPORAL_SCALER_PATH.is_file():
        raise FileNotFoundError(f"Temporal scaler not found: {TEMPORAL_SCALER_PATH}")
    scaler = joblib.load(TEMPORAL_SCALER_PATH)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = VANETTemporalMLP(TemporalMLPConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return ("mlp", model, scaler, ckpt.get("feature_columns", TEMPORAL_FEATURES))


def build_temporal_feature_row(
    t: float,
    x: float,
    y: float,
    speed: float,
    accel: float,
    heading_deg: float,
    prev_state: dict[str, float] | None,
) -> tuple[list[float], dict[str, float]]:
    """Convert SUMO vehicle kinematics + previous BSM into exact 18 TEMPORAL_FEATURES."""
    rad = math.radians(heading_deg)
    hedx = math.sin(rad)
    hedy = math.cos(rad)
    spdx = speed * hedx
    spdy = speed * hedy
    aclx = accel * hedx
    acly = accel * hedy
    speed_mag = math.hypot(spdx, spdy)
    accel_mag = math.hypot(aclx, acly)
    heading_mag = math.hypot(hedx, hedy)

    if prev_state is None:
        dt = 0.0
        speed_chg = 0.0
        accel_chg = 0.0
        pos_disp = 0.0
        imp_spd = 0.0
        mismatch = 0.0
        is_first = 1.0
        accel_mismatch = 0.0
        speed_ratio = 1.0
    else:
        dt = max(t - prev_state["t"], 1e-3)
        pos_disp = math.hypot(x - prev_state["x"], y - prev_state["y"])
        imp_spd = pos_disp / dt
        speed_chg = speed_mag - prev_state["speed_mag"]
        accel_chg = accel_mag - prev_state["accel_mag"]
        mismatch = abs(imp_spd - speed_mag)
        is_first = 0.0
        safe_dt = max(min(dt, 100.0), 0.1)
        accel_mismatch = max(-1000.0, min(1000.0, abs(speed_chg) / safe_dt - accel_mag))
        speed_ratio = max(0.0, min(1000.0, imp_spd / (speed_mag + 0.5)))

    cur_state = {
        "t": t,
        "x": x,
        "y": y,
        "speed_mag": speed_mag,
        "accel_mag": accel_mag,
    }
    row = [
        spdx, spdy, aclx, acly, hedx, hedy,
        speed_mag, accel_mag, heading_mag,
        dt, speed_chg, accel_chg, pos_disp, imp_spd, mismatch,
        is_first, accel_mismatch, speed_ratio,
    ]
    return row, cur_state


def inject_attack(
    x: float,
    y: float,
    speed: float,
    accel: float,
    heading_deg: float,
    attack_type: str,
    t: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Inject realistic falsified BSM claims matching VeReMi attack families."""
    if attack_type == "position_offset_drift":
        # Progressive spoofed position offset (violates speed-position physics continuously)
        drift = 45.0 * (1.0 + 0.5 * math.sin(t * 0.7))
        return x + drift, y - drift * 0.8, speed, accel, heading_deg
    if attack_type == "random_pos_jump":
        return (
            x + float(rng.uniform(-250.0, 250.0)),
            y + float(rng.uniform(-250.0, 250.0)),
            speed, accel, heading_deg,
        )
    if attack_type == "speed_spoofing":
        # Claims inflated speed while true displacement remains normal
        return x, y, max(speed * 3.0, 32.0) + float(rng.uniform(0.0, 8.0)), accel, heading_deg
    if attack_type == "sudden_stop_ghost":
        # Claims stopped vehicle while physically moving
        return x, y, 0.0, -4.5, heading_deg
    if attack_type == "accel_spoofing":
        # Spoofs large oscillating position-inconsistent acceleration & slight speed lie
        sign = 1.0 if int(t) % 2 == 0 else -1.0
        return x + sign * 25.0, y, speed, sign * 4.5, heading_deg
    return x, y, speed, accel, heading_deg


def predict_batch(
    detector: tuple[Any, Any, Any, list[str]],
    raw_matrix: np.ndarray,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, float]:
    kind, model, scaler, feat_names = detector
    t0 = time.perf_counter()
    if kind == "mlp":
        scaled, _ = transform_temporal_matrix(raw_matrix, scaler=scaler)
        with torch.no_grad():
            probs = torch.sigmoid(model(torch.from_numpy(scaled))).numpy()
        preds = (probs >= threshold).astype(np.int64)
    else:
        probs = model.predict_proba(raw_matrix.astype(np.float32))[:, 1]
        preds = (probs >= threshold).astype(np.int64)
    return preds, probs, (time.perf_counter() - t0) * 1000.0


def run_sumo_realtime(
    scenario: str = "medium",
    mode: str = "sumo",
    model_name: str = "adaptive_fl",
    attack_ratio: float = 0.25,
    attack_start_time: float = 15.0,
    end_time: int = 120,
    delay: float = 0.0,
    comm_range: float = 100.0,
    threshold: float = 0.5,
    seed: int = 42,
    output_csv: Path | None = None,
    output_summary: Path | None = None,
) -> dict[str, Any]:
    route_file = SUMO_DIR / f"{scenario}_traffic.rou.xml"
    net_file = SUMO_DIR / "network.net.xml"
    if not route_file.is_file() or not net_file.is_file():
        raise FileNotFoundError(f"SUMO network/route file missing: {net_file}, {route_file}")

    detector = load_detector(model_name)
    rng = np.random.default_rng(seed)

    drift_monitor = None
    scaler_ref = None
    if TEMPORAL_SPLIT_PATH.is_file() and TEMPORAL_SCALER_PATH.is_file():
        scaler_ref = joblib.load(TEMPORAL_SCALER_PATH)
        with np.load(TEMPORAL_SPLIT_PATH, allow_pickle=False) as d:
            X_ref = d["X_train"][:4000]
        drift_monitor = FeatureDriftMonitor(X_ref, TEMPORAL_FEATURES)

    sumo_bin = sumolib.checkBinary(mode)
    cmd = [
        sumo_bin, "-n", str(net_file), "-r", str(route_file),
        "--begin", "0", "--end", str(end_time), "--step-length", "1", "--no-step-log", "true",
    ]
    if mode == "sumo-gui":
        cmd.extend(["--start", "true", "--quit-on-end", "false"])

    out_csv = output_csv or (EVAL_DIR / "live_sumo_telemetry.csv")
    out_sum = output_summary or (EVAL_DIR / "sumo_realtime_summary.json")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    assigned_attacks: dict[str, str] = {}
    prev_bsm: dict[str, dict[str, float]] = {}
    telemetry_rows: list[dict[str, Any]] = []
    drift_buf: list[list[float]] = []
    drift_timeline: list[dict[str, Any]] = []
    alert_count = 0

    print(f"\n=== Real-Time SUMO Attack Detection (18-Feature Temporal FL) ===")
    print(f"Mode: {mode} | Scenario: {scenario} | Model: {model_name}")
    print(f"Attack ratio: {attack_ratio:.0%} | Start: t={attack_start_time}s | Threshold: {threshold}")
    print("Legend (GUI): Green=Normal(TN) | Red=Detected Attack(TP) | Orange=Missed(FN) | Yellow=False Alarm(FP)\n")

    traci.start(cmd)
    try:
        while traci.simulation.getTime() < end_time:
            traci.simulationStep()
            t = float(traci.simulation.getTime())
            vehicle_ids = list(traci.vehicle.getIDList())
            if not vehicle_ids:
                continue

            for vid in vehicle_ids:
                if vid not in assigned_attacks:
                    assigned_attacks[vid] = (
                        str(rng.choice(SUMO_ATTACK_TYPES)) if rng.random() < attack_ratio else "Normal"
                    )

            true_states = []
            for vid in vehicle_ids:
                px, py = traci.vehicle.getPosition(vid)
                true_states.append((
                    vid, px, py,
                    float(traci.vehicle.getSpeed(vid)),
                    float(traci.vehicle.getAcceleration(vid)),
                    float(traci.vehicle.getAngle(vid)),
                ))

            positions = np.array([(s[1], s[2]) for s in true_states], dtype=np.float64)
            dists = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
            neighbor_counts = np.sum((dists <= comm_range) & (dists > 0.0), axis=1)

            feat_rows = []
            meta_rows = []
            for idx, (vid, px, py, spd, acc, hdg) in enumerate(true_states):
                role = assigned_attacks[vid]
                is_attack = int(role != "Normal" and t >= attack_start_time)
                atk_label = role if is_attack else "Normal"
                if is_attack:
                    cx, cy, cspd, cacc, chdg = inject_attack(px, py, spd, acc, hdg, role, t, rng)
                else:
                    cx, cy, cspd, cacc, chdg = px, py, spd, acc, hdg

                feat_vec, new_state = build_temporal_feature_row(
                    t, cx, cy, cspd, cacc, chdg, prev_bsm.get(vid)
                )
                prev_bsm[vid] = new_state
                feat_rows.append(feat_vec)
                meta_rows.append((vid, px, py, cx, cy, spd, cspd, acc, cacc, hdg, int(neighbor_counts[idx]), is_attack, atk_label))

            feat_mat = np.asarray(feat_rows, dtype=np.float64)
            preds, probs, batch_ms = predict_batch(detector, feat_mat, threshold=threshold)
            per_veh_ms = batch_ms / max(len(vehicle_ids), 1)

            if drift_monitor is not None and scaler_ref is not None:
                scaled_cur, _ = transform_temporal_matrix(feat_mat, scaler=scaler_ref)
                drift_buf.extend(scaled_cur.tolist())
                if len(drift_buf) >= 200 and int(t) % 20 == 0:
                    dr = drift_monitor.evaluate(np.asarray(drift_buf[-400:], dtype=np.float64))
                    drift_timeline.append(
                        {"timestamp": t, "status": dr["status"], "mean_psi": dr["mean_psi"], "max_psi": dr["max_psi"], "drifted_features": dr["drifted_features"]}
                    )
                    if dr["status"] == "drift":
                        print(f"[DRIFT ALERT t={t:5.1f}s] Mean PSI={dr['mean_psi']:.3f}, Max PSI={dr['max_psi']:.3f}, Top={dr['drifted_features'][:3]}")

            for m_row, pred, prob in zip(meta_rows, preds, probs):
                vid, px, py, cx, cy, spd, cspd, acc, cacc, hdg, nbrs, is_atk, atk_lbl = m_row
                pred_i = int(pred)
                if is_atk == 1 and pred_i == 1:
                    status, color = "TP_Detected_Attack", COLOR_TP
                    alert_count += 1
                elif is_atk == 0 and pred_i == 0:
                    status, color = "TN_Normal", COLOR_TN
                elif is_atk == 1 and pred_i == 0:
                    status, color = "FN_Missed_Attack", COLOR_FN
                else:
                    status, color = "FP_False_Alarm", COLOR_FP
                    alert_count += 1

                if mode == "sumo-gui":
                    try:
                        traci.vehicle.setColor(vid, color)
                        traci.vehicle.setParameter(vid, "fl_status", status)
                        traci.vehicle.setParameter(vid, "fl_attack_prob", f"{float(prob):.3f}")
                    except traci.TraCIException:
                        pass

                telemetry_rows.append({
                    "timestamp": t, "vehicle_id": vid,
                    "true_x": px, "true_y": py, "claimed_x": cx, "claimed_y": cy,
                    "true_speed": spd, "claimed_speed": cspd,
                    "true_accel": acc, "claimed_accel": cacc,
                    "heading_deg": hdg, "neighbors_in_range": nbrs,
                    "attack_type": atk_lbl, "true_label": is_atk, "predicted_label": pred_i,
                    "attack_probability": float(prob), "classification_status": status,
                    "alert_raised": int(pred_i == 1), "detection_latency_ms": per_veh_ms,
                })

            if int(t) % 10 == 0 or (mode == "sumo-gui" and int(t) % 5 == 0):
                n_atk = sum(1 for m in meta_rows if m[11] == 1)
                n_det = sum(1 for m, p in zip(meta_rows, preds) if m[11] == 1 and int(p) == 1)
                n_fp = sum(1 for m, p in zip(meta_rows, preds) if m[11] == 0 and int(p) == 1)
                print(f"[t={t:5.1f}s] Active={len(vehicle_ids):2d} | TrueAtk={n_atk:2d} | TP={n_det:2d} | FP={n_fp:2d} | Latency={per_veh_ms:.3f} ms/veh")

            if delay > 0 and mode == "sumo-gui":
                time.sleep(delay)
    finally:
        traci.close()

    df = pd.DataFrame(telemetry_rows)
    df.to_csv(out_csv, index=False)

    y_true = df["true_label"].to_numpy(dtype=np.int64)
    y_pred = df["predicted_label"].to_numpy(dtype=np.int64)
    metrics = binary_classification_metrics(y_true, y_pred)

    per_attack = {}
    for atk in sorted(df["attack_type"].unique()):
        if atk == "Normal":
            continue
        sub = df[df["attack_type"] == atk]
        per_attack[atk] = {
            "messages": int(len(sub)),
            "detected": int(sub["predicted_label"].sum()),
            "detection_rate": float(sub["predicted_label"].mean()),
            "avg_probability": float(sub["attack_probability"].mean()),
        }

    summary = {
        "scenario": scenario, "mode": mode, "model_name": model_name,
        "feature_set": "18_temporal_physics_consistency",
        "attack_ratio": attack_ratio, "attack_start_time": attack_start_time, "threshold": threshold,
        "total_messages": int(len(df)), "unique_vehicles": int(df["vehicle_id"].nunique()),
        "malicious_vehicles": int(sum(1 for r in assigned_attacks.values() if r != "Normal")),
        "total_alerts_raised": int(alert_count),
        "avg_detection_latency_ms": float(df["detection_latency_ms"].mean()),
        "p95_detection_latency_ms": float(df["detection_latency_ms"].quantile(0.95)),
        "metrics": metrics, "per_attack_detection": per_attack,
        "drift_timeline": drift_timeline, "telemetry_csv": str(out_csv),
    }
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SUMO Attack Detection Summary ===")
    print(f"Messages processed : {summary['total_messages']:,}")
    print(f"Unique vehicles    : {summary['unique_vehicles']} ({summary['malicious_vehicles']} attackers)")
    print(f"Accuracy           : {metrics['accuracy']:.4f}")
    print(f"Precision (Attack) : {metrics['precision']:.4f}")
    print(f"Recall (Attack)    : {metrics['recall']:.4f}")
    print(f"F1-score (Attack)  : {metrics['f1_score']:.4f}")
    print(f"FPR / FNR          : {metrics['fpr']:.4f} / {metrics['fnr']:.4f}")
    print(f"Avg / P95 Latency  : {summary['avg_detection_latency_ms']:.3f} / {summary['p95_detection_latency_ms']:.3f} ms/veh")
    print("Per-attack detection rate:")
    for atk, info in per_attack.items():
        print(f"  - {atk:22s}: {info['detected']:4d}/{info['messages']:4d} ({info['detection_rate']:.1%})")
    print(f"Telemetry saved    : {out_csv}\nSummary saved      : {out_sum}\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time SUMO + TraCI Temporal FL Attack Detection")
    parser.add_argument("--scenario", choices=["low", "medium", "high"], default="medium")
    parser.add_argument("--mode", choices=["sumo", "sumo-gui"], default="sumo")
    parser.add_argument("--model", choices=list(MODEL_PATHS), default="adaptive_fl")
    parser.add_argument("--attack-ratio", type=float, default=0.25)
    parser.add_argument("--attack-start", type=float, default=15.0)
    parser.add_argument("--end-time", type=int, default=120)
    parser.add_argument("--delay", type=float, default=0.12)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_sumo_realtime(
        scenario=args.scenario, mode=args.mode, model_name=args.model,
        attack_ratio=args.attack_ratio, attack_start_time=args.attack_start,
        end_time=args.end_time, delay=args.delay, threshold=args.threshold, seed=args.seed,
    )


if __name__ == "__main__":
    main()
