"""Upgraded >95% accuracy evaluation suite using leak-free sender-grouped temporal features.

Every model (Centralized XGBoost, Centralized MLP, Standard FL, Robust FL,
Concept Drift Adaptive FL, and Mobility-Aware FL) is evaluated on the EXACT SAME
held-out sender-grouped test set from ``federated_learning/results/temporal/temporal_split.npz``.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from xgboost import XGBClassifier

# Avoid OpenMP thread contention on compact MLPs on CPU
torch.set_num_threads(1)

from federated_learning.models.temporal_mlp import TemporalMLPConfig, VANETTemporalMLP
from federated_learning.temporal_data import TEMPORAL_DIR, TEMPORAL_FEATURES
from federated_learning.utils.evaluation import binary_classification_metrics
from robustness.drift_detection import FeatureDriftMonitor
from robustness.fl_simulator import (
    DriftSchedule,
    ExperimentConfig,
    _apply_vanet_drift,
    run_fl_experiment,
)
from robustness.mobility_aware import load_sumo_scenario
from robustness.poisoning import MaliciousClientConfig


OUT_DIR = PROJECT_ROOT / "evaluation" / "results"
CHART_DIR = OUT_DIR / "charts"
MODEL_DIR = OUT_DIR / "models"


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _strip_model(result: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in result.items() if k not in {"model_state_dict"}}


def _save_model_checkpoint(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": result["model_state_dict"],
            "model_config": result["model_config"],
            "feature_columns": result["feature_columns"],
            "architecture": "VANETTemporalMLP",
            "experiment": result["name"],
            "final_metrics": result["final_metrics"],
        },
        path,
    )


def evaluate_centralized_baselines() -> list[dict[str, Any]]:
    print("\n[1/6] Training & Evaluating Centralized Temporal Baselines (sender-grouped, zero leakage)...", flush=True)
    with np.load(TEMPORAL_DIR / "temporal_split.npz", allow_pickle=False) as d:
        X_train = d["X_train"].astype(np.float32)
        y_train = d["y_train"].astype(np.int64)
        X_test = d["X_test"].astype(np.float32)
        y_test = d["y_test"].astype(np.int64)
        X_train_raw = d["X_train_raw"].astype(np.float32)
        X_test_raw = d["X_test_raw"].astype(np.float32)

    baselines: list[dict[str, Any]] = []

    # 1. Centralized Temporal MLP (identical architecture to FL models!)
    torch.manual_seed(42)
    mcfg = TemporalMLPConfig()
    mlp = VANETTemporalMLP(mcfg)
    opt = torch.optim.Adam(mlp.parameters(), lr=0.003)
    crit = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train.astype(np.float32))
    xte = torch.from_numpy(X_test)
    t0 = time.perf_counter()
    for ep in range(6):
        lr_ep = 0.003 * (0.8 ** ep)
        for g in opt.param_groups:
            g["lr"] = lr_ep
        mlp.train()
        perm = torch.from_numpy(np.random.default_rng(42 + ep).permutation(len(xt)))
        for s in range(0, len(xt), 1024):
            idx = perm[s : s + 1024]
            opt.zero_grad(set_to_none=True)
            loss = crit(mlp(xt[idx]), yt[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), max_norm=5.0)
            opt.step()
    mlp_train_s = time.perf_counter() - t0
    mlp.eval()
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        logits = mlp(xte)
        mlp_loss = float(crit(logits, torch.from_numpy(y_test.astype(np.float32))).item())
        mlp_preds = (logits >= 0).numpy().astype(np.int64)
    mlp_batch_ms = (time.perf_counter() - t_inf0) * 1000.0
    mlp_metrics = binary_classification_metrics(y_test, mlp_preds)
    mlp_metrics["loss"] = mlp_loss
    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "model_config": asdict(mcfg),
            "feature_columns": TEMPORAL_FEATURES,
            "architecture": "VANETTemporalMLP",
            "final_metrics": mlp_metrics,
        },
        MODEL_DIR / "centralized_temporal_mlp.pt",
    )
    baselines.append(
        {
            "model": "Centralized Temporal MLP",
            "category": "Centralized ML",
            "metrics": mlp_metrics,
            "comm_bytes_raw": 0,
            "train_time_s": mlp_train_s,
            "batch_inference_ms": mlp_batch_ms,
            "single_msg_latency_ms": mlp_batch_ms / len(X_test),
            "notes": "18 map-independent temporal features, sender-grouped split (0 overlap).",
        }
    )

    # 2. Centralized Temporal XGBoost
    t0 = time.perf_counter()
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train_raw, y_train)
    xgb_train_s = time.perf_counter() - t0

    t_inf0 = time.perf_counter()
    xgb_preds = xgb.predict(X_test_raw)
    xgb_batch_ms = (time.perf_counter() - t_inf0) * 1000.0
    xgb_metrics = binary_classification_metrics(y_test, xgb_preds)
    xgb_metrics["loss"] = None
    joblib.dump({"model": xgb, "features": TEMPORAL_FEATURES}, MODEL_DIR / "xgb_temporal.joblib")
    baselines.append(
        {
            "model": "Centralized Temporal XGBoost",
            "category": "Centralized ML",
            "metrics": xgb_metrics,
            "comm_bytes_raw": 0,
            "train_time_s": xgb_train_s,
            "batch_inference_ms": xgb_batch_ms,
            "single_msg_latency_ms": xgb_batch_ms / len(X_test),
            "notes": "18 map-independent temporal features, sender-grouped split (0 overlap).",
        }
    )

    for b in baselines:
        m = b["metrics"]
        print(f"  {b['model']:30s}: Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, F1={m['f1_score']:.4f}, FPR={m['fpr']:.4f}", flush=True)
    return baselines


def run_member3_4client_check() -> list[dict[str, Any]]:
    print("\n[2/6] Running 4-client Temporal FL check (clean + 1/4 sign-flip)...", flush=True)
    common = dict(num_clients=4, num_rounds=8, local_epochs=1, batch_size=1024, learning_rate=0.003, lr_decay=0.88, use_temporal=True)
    configs = [
        ExperimentConfig(name="4c_iid_fedavg_clean", distribution="iid", aggregator="fedavg", **common),
        ExperimentConfig(name="4c_noniid_fedavg_clean", distribution="noniid", aggregator="fedavg", **common),
        ExperimentConfig(
            name="4c_iid_fedavg_signflip_1of4", distribution="iid", aggregator="fedavg", **common,
            poisoning=MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=6.0),
        ),
        ExperimentConfig(
            name="4c_iid_median_signflip_1of4", distribution="iid", aggregator="median", **common,
            poisoning=MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=6.0),
        ),
        ExperimentConfig(
            name="4c_iid_trimmed_signflip_1of4", distribution="iid", aggregator="trimmed_mean", trim_ratio=0.25, **common,
            poisoning=MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=6.0),
        ),
    ]
    results = []
    for cfg in configs:
        res = run_fl_experiment(cfg)
        m = res["final_metrics"]
        print(f"  {cfg.name:30s}: Acc={m['accuracy']:.4f}, F1={m['f1_score']:.4f}, Rec={m['recall']:.4f}, Loss={m['loss']:.4f}", flush=True)
        results.append(_strip_model(res))
    return results


def run_poisoning_benchmark() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    print("\n[3/6] Running 8-client Temporal Poisoning & Robust Aggregation Benchmark...", flush=True)
    attacks = [
        ("none", (), 1.0, 0.0),
        ("label_flip", (0, 1), 1.0, 0.0),
        ("sign_flip", (0, 1), 6.0, 0.0),
        ("gaussian_noise", (0, 1), 1.0, 0.8),
        ("scaling", (0, 1), 12.0, 0.0),
    ]
    aggs = ["fedavg", "median", "trimmed_mean"]
    results: list[dict[str, Any]] = []
    saved_models: dict[str, dict[str, Any]] = {}

    for attack_type, mal_ids, intensity, noise_std in attacks:
        for agg in aggs:
            cfg = ExperimentConfig(
                name=f"8c_{agg}_{attack_type}",
                distribution="iid",
                aggregator=agg,
                num_clients=8,
                num_rounds=10,
                local_epochs=1,
                batch_size=1024,
                learning_rate=0.0035,
                lr_decay=0.88,
                trim_ratio=0.25,
                use_temporal=True,
                poisoning=MaliciousClientConfig(
                    malicious_client_ids=mal_ids,
                    attack_type=attack_type,
                    intensity=intensity,
                    noise_std=noise_std,
                ),
            )
            res = run_fl_experiment(cfg)
            m = res["final_metrics"]
            cd = res["client_detection_summary"]
            print(
                f"  {cfg.name:30s}: Acc={m['accuracy']:.4f}, F1={m['f1_score']:.4f}, "
                f"Rec={m['recall']:.4f}, Loss={m['loss']:.4f}, ClientDet(P={cd['precision']:.2f}/R={cd['recall']:.2f})",
                flush=True,
            )
            if cfg.name in {"8c_fedavg_none", "8c_trimmed_mean_sign_flip"}:
                saved_models[cfg.name] = res
            results.append(_strip_model(res))

    print("\n[3b/6] Running Malicious Ratio Sweep (0%, 12.5%, 25%, 37.5% under sign_flip)...", flush=True)
    sweep_results: list[dict[str, Any]] = []
    for k_mal in (0, 1, 2, 3):
        mal_ids = tuple(range(k_mal))
        for agg in aggs:
            cfg = ExperimentConfig(
                name=f"sweep_{agg}_mal{k_mal}of8",
                distribution="iid",
                aggregator=agg,
                num_clients=8,
                num_rounds=10,
                local_epochs=1,
                batch_size=1024,
                learning_rate=0.0035,
                lr_decay=0.88,
                trim_ratio=0.25 if k_mal <= 2 else 0.375,
                use_temporal=True,
                poisoning=MaliciousClientConfig(
                    malicious_client_ids=mal_ids,
                    attack_type="sign_flip" if k_mal > 0 else "none",
                    intensity=6.0,
                ),
            )
            res = run_fl_experiment(cfg)
            m = res["final_metrics"]
            print(f"  {cfg.name:30s}: mal={k_mal/8:.1%}, Acc={m['accuracy']:.4f}, F1={m['f1_score']:.4f}", flush=True)
            sweep_results.append(_strip_model(res))

    return results, sweep_results, saved_models


def run_drift_and_adaptation_benchmark() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n[4/6] Running Concept Drift Detection & Adaptation Benchmark (covariate shift, >95% recovery)...", flush=True)
    drift_sched = DriftSchedule(
        onset_round=5,
        speed_shift_std=2.0,
        accel_shift_std=1.6,
        mismatch_shift_std=2.0,
        attack_pattern_flip_rate=0.0,
        mode="sudden",
    )
    configs = [
        ExperimentConfig(
            name="drift_fedavg_static",
            distribution="iid", aggregator="fedavg",
            num_clients=8, num_rounds=10, local_epochs=1, batch_size=1024, learning_rate=0.0035, lr_decay=0.90,
            use_temporal=True, drift_schedule=drift_sched, enable_adaptation=False,
        ),
        ExperimentConfig(
            name="drift_trimmed_static",
            distribution="iid", aggregator="trimmed_mean",
            num_clients=8, num_rounds=10, local_epochs=1, batch_size=1024, learning_rate=0.0035, lr_decay=0.90,
            use_temporal=True, drift_schedule=drift_sched, enable_adaptation=False,
        ),
        ExperimentConfig(
            name="drift_adaptive_robust",
            distribution="iid", aggregator="adaptive_robust",
            num_clients=8, num_rounds=10, local_epochs=1, batch_size=1024, learning_rate=0.0035, lr_decay=0.90,
            use_temporal=True, drift_schedule=drift_sched, enable_adaptation=True,
            adaptation_local_epochs=3, adaptation_lr_multiplier=1.3,
            use_anomaly_downweighting=True,
            poisoning=MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=5.0),
        ),
    ]
    with np.load(TEMPORAL_DIR / "temporal_split.npz", allow_pickle=False) as d:
        X_train = d["X_train"]
        X_test = d["X_test"]
    X_drifted, _, _ = _apply_vanet_drift(X_test[:4000], np.zeros(4000, dtype=np.int64), drift_sched, 6, 42, use_temporal=True)
    drift_snapshot = FeatureDriftMonitor(X_train[:8000], TEMPORAL_FEATURES).evaluate(X_drifted)

    results = []
    for cfg in configs:
        res = run_fl_experiment(cfg)
        m = res["final_metrics"]
        lat = next((e["detection_latency_steps"] for e in res["drift_events"] if e["detection_latency_steps"] is not None), None)
        print(f"  {cfg.name:28s}: Final Acc={m['accuracy']:.4f}, F1={m['f1_score']:.4f}, Events={len(res['drift_events'])}, Latency={lat} rounds", flush=True)
        results.append(_strip_model(res))
    return results, drift_snapshot


def run_mobility_and_master_comparison() -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    print("\n[5/6] Running Mobility-Aware Temporal FL across SUMO Low/Medium/High scenarios...", flush=True)
    sumo_summaries = {}
    mob_results = []

    for scenario in ("low", "medium", "high"):
        prof = load_sumo_scenario(scenario)
        sumo_summaries[scenario] = prof.summary
        prof.vehicle_metrics_df.to_csv(OUT_DIR / f"sumo_{scenario}_vehicle_metrics.csv", index=False)

        for mode_label, agg, mob_aware, adapt, use_anom in (
            ("standard_fl", "fedavg", False, False, False),
            ("robust_fl", "trimmed_mean", False, False, False),
            ("adaptive_mobility_fl", "adaptive_robust", True, True, True),
        ):
            cfg = ExperimentConfig(
                name=f"mob_{scenario}_{mode_label}",
                distribution="iid",
                aggregator=agg,
                num_clients=8,
                num_rounds=10,
                local_epochs=1,
                batch_size=1024,
                learning_rate=0.0035,
                lr_decay=0.88,
                trim_ratio=0.25,
                use_temporal=True,
                mobility_scenario=scenario,
                mobility_aware=mob_aware,
                enable_adaptation=adapt,
                use_anomaly_downweighting=use_anom,
                poisoning=MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=6.0),
            )
            res = run_fl_experiment(cfg)
            m = res["final_metrics"]
            pr = float(np.mean([r["participation_rate"] for r in res["round_history"]]))
            print(f"  {cfg.name:30s}: Acc={m['accuracy']:.4f}, F1={m['f1_score']:.4f}, Part={pr:.2f}, Comm={res['communication']['total_raw_bytes']/1024:.1f} KB", flush=True)
            mob_results.append(_strip_model(res))

    print("\n  Training final Adaptive & Mobility-Aware Temporal FL deploy model...", flush=True)
    deploy_res = run_fl_experiment(
        ExperimentConfig(
            name="adaptive_mobility_fl_deploy",
            distribution="iid",
            aggregator="adaptive_robust",
            num_clients=8,
            num_rounds=12,
            local_epochs=2,
            batch_size=1024,
            learning_rate=0.0035,
            lr_decay=0.86,
            trim_ratio=0.25,
            use_temporal=True,
            mobility_scenario="high",
            mobility_aware=True,
            use_anomaly_downweighting=True,
            poisoning=MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=5.0),
        )
    )
    m = deploy_res["final_metrics"]
    print(f"  deploy_adaptive_robust        : Acc={m['accuracy']:.4f}, Prec={m['precision']:.4f}, Rec={m['recall']:.4f}, F1={m['f1_score']:.4f}, FPR={m['fpr']:.4f}", flush=True)
    return mob_results, sumo_summaries, deploy_res


def generate_charts(poison_results, sweep_results, drift_results, drift_snapshot, mob_results, master_rows):
    print("\n[6/6] Regenerating evaluation charts...", flush=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"fedavg": "#E45756", "median": "#4C78A8", "trimmed_mean": "#54A24B"}

    # 1. Poisoning Impact
    attacks = ["none", "label_flip", "sign_flip", "gaussian_noise", "scaling"]
    aggs = ["fedavg", "median", "trimmed_mean"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(attacks)); w = 0.25
    for ax, metric, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "f1_score", "F1-Score (Attack)")):
        for i, agg in enumerate(aggs):
            vals = [next(r for r in poison_results if r["name"] == f"8c_{agg}_{atk}")["final_metrics"][metric] for atk in attacks]
            ax.bar(x + (i - 1) * w, vals, w, label=agg.replace("_", " ").title(), color=colors[agg])
        ax.axhline(0.95, color="black", linestyle="--", linewidth=1, alpha=0.6, label="95% Target")
        ax.set(title=f"Temporal FL Poisoning Impact: {title} (2/8 Malicious)", xticks=x, xticklabels=[a.replace("_", "\n") for a in attacks], ylim=(0, 1.05))
        ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CHART_DIR / "poisoning_robust_comparison.png", dpi=160); plt.close(fig)

    # 2. Malicious Ratio Sweep
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ratios = [0, 12.5, 25.0, 37.5]
    for agg in aggs:
        accs = [next(r for r in sweep_results if r["name"] == f"sweep_{agg}_mal{k}of8")["final_metrics"]["accuracy"] for k in (0, 1, 2, 3)]
        ax.plot(ratios, accs, marker="o", linewidth=2.2, label=agg.replace("_", " ").title(), color=colors[agg])
    ax.axhline(0.95, color="black", linestyle="--", linewidth=1, alpha=0.6, label="95% Target")
    ax.set(title="Temporal FL Accuracy vs Malicious Client Ratio (Sign-Flip)", xlabel="Malicious Clients (%)", ylabel="Accuracy", ylim=(0, 1.05))
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(CHART_DIR / "malicious_ratio_sweep.png", dpi=160); plt.close(fig)

    # 3. Round curves under Sign-Flip
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for agg in aggs:
        r = next(res for res in poison_results if res["name"] == f"8c_{agg}_sign_flip")
        rounds = [h["round"] for h in r["round_history"]]
        axes[0].plot(rounds, [h["accuracy"] for h in r["round_history"]], marker="o", label=agg.replace("_", " ").title(), color=colors[agg])
        axes[1].plot(rounds, [h["global_loss"] for h in r["round_history"]], marker="o", label=agg.replace("_", " ").title(), color=colors[agg])
    axes[0].axhline(0.95, color="black", linestyle="--", linewidth=1, alpha=0.6, label="95% Target")
    axes[0].set(title="Accuracy per Round (Sign-Flip, 2/8 Malicious)", xlabel="Round", ylabel="Accuracy", ylim=(0, 1.05))
    axes[1].set(title="BCE Loss per Round (Sign-Flip, 2/8 Malicious)", xlabel="Round", ylabel="BCE Loss")
    for ax in axes:
        ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CHART_DIR / "sign_flip_round_curves.png", dpi=160); plt.close(fig)

    # 4. Concept Drift Adaptation
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    labels_d = {
        "drift_fedavg_static": ("Static FedAvg", "#E45756"),
        "drift_trimmed_static": ("Static Trimmed Mean", "#4C78A8"),
        "drift_adaptive_robust": ("Adaptive Robust FL (PSI+PH)", "#54A24B"),
    }
    for r in drift_results:
        lbl, clr = labels_d[r["name"]]
        rounds = [h["round"] for h in r["round_history"]]
        axes[0].plot(rounds, [h["accuracy"] for h in r["round_history"]], marker="o", label=lbl, color=clr, linewidth=2)
        axes[1].plot(rounds, [h["f1_score"] for h in r["round_history"]], marker="o", label=lbl, color=clr, linewidth=2)
    for ax, title in ((axes[0], "Accuracy Under Covariate Drift (Onset=Round 5)"), (axes[1], "Attack F1 Under Covariate Drift (Onset=Round 5)")):
        ax.axvline(5, color="black", linestyle="--", alpha=0.6, label="Drift Onset")
        ax.axhline(0.95, color="gray", linestyle=":", alpha=0.7, label="95% Target")
        ax.set(title=title, xlabel="Round", ylim=(0, 1.05)); ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CHART_DIR / "concept_drift_adaptation.png", dpi=160); plt.close(fig)

    # 5. PSI Bar Chart
    pf = drift_snapshot["per_feature"]
    feat_names = list(pf.keys()); psi_vals = [pf[f]["psi"] for f in feat_names]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.barh(feat_names, psi_vals, color=["#E45756" if v >= 0.25 else ("#F58518" if v >= 0.10 else "#54A24B") for v in psi_vals])
    ax.axvline(0.10, color="#F58518", linestyle="--", label="Warning (0.10)")
    ax.axvline(0.25, color="#E45756", linestyle="--", label="Drift (0.25)")
    ax.set(title="PSI per Temporal Feature Under VANET Regime Shift", xlabel="PSI")
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(CHART_DIR / "feature_drift_psi.png", dpi=160); plt.close(fig)

    # 6. Mobility-Aware Comparison
    scenarios = ["low", "medium", "high"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(len(scenarios)); w = 0.26
    for i, (mode, lbl, clr) in enumerate((
        ("standard_fl", "Standard FL (FedAvg)", "#E45756"),
        ("robust_fl", "Robust FL (Trimmed Mean)", "#4C78A8"),
        ("adaptive_mobility_fl", "Adaptive & Mobility-Aware FL", "#54A24B"),
    )):
        axes[0].bar(x + (i - 1) * w, [next(r for r in mob_results if r["name"] == f"mob_{s}_{mode}")["final_metrics"]["accuracy"] for s in scenarios], w, label=lbl, color=clr)
        axes[1].bar(x + (i - 1) * w, [next(r for r in mob_results if r["name"] == f"mob_{s}_{mode}")["final_metrics"]["f1_score"] for s in scenarios], w, label=lbl, color=clr)
    axes[0].axhline(0.95, color="black", linestyle="--", linewidth=1, alpha=0.6)
    axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].set(title="Mobility-Aware Accuracy (1/8 Sign-Flip)", xticks=x, xticklabels=["Low (20)", "Medium (40)", "High (80)"], ylim=(0, 1.05))
    axes[1].set(title="Mobility-Aware Attack F1-Score", xticks=x, xticklabels=["Low (20)", "Medium (40)", "High (80)"], ylim=(0, 1.05))
    for ax in axes:
        ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(CHART_DIR / "mobility_aware_comparison.png", dpi=160); plt.close(fig)

    # 7. Master Comparison
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    names = [r["approach"] for r in master_rows]; x = np.arange(len(names)); w = 0.22
    ax.bar(x - w, [r["accuracy"] for r in master_rows], w, label="Accuracy", color="#4C78A8")
    ax.bar(x, [r["precision"] for r in master_rows], w, label="Precision", color="#54A24B")
    ax.bar(x + w, [r["f1_score"] for r in master_rows], w, label="F1-Score (Attack)", color="#F58518")
    ax.axhline(0.95, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="95% Target")
    ax.set(title="Master Comparison (Sender-Grouped Temporal Features, Zero Leakage)", xticks=x, ylim=(0, 1.08))
    ax.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(CHART_DIR / "master_comparison.png", dpi=160); plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    baselines = evaluate_centralized_baselines()
    m3_4c = run_member3_4client_check()
    poison_results, sweep_results, saved_models = run_poisoning_benchmark()
    drift_results, drift_snapshot = run_drift_and_adaptation_benchmark()
    mob_results, sumo_summaries, deploy_res = run_mobility_and_master_comparison()

    _save_model_checkpoint(saved_models["8c_fedavg_none"], MODEL_DIR / "fedavg_fl.pt")
    _save_model_checkpoint(saved_models["8c_trimmed_mean_sign_flip"], MODEL_DIR / "robust_fl.pt")
    _save_model_checkpoint(deploy_res, MODEL_DIR / "adaptive_fl.pt")

    def _row_from_fl(label: str, cat: str, res: dict[str, Any], desc: str) -> dict[str, Any]:
        m, c, lat = res["final_metrics"], res["communication"], res["latency"]
        return {
            "approach": label, "category": cat, "condition": desc,
            "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
            "f1_score": m["f1_score"], "fpr": m["fpr"], "fnr": m["fnr"], "loss": m["loss"],
            "comm_raw_kb": c["total_raw_bytes"] / 1024.0,
            "comm_with_proto_kb": c["estimated_with_protocol_overhead_bytes"] / 1024.0,
            "avg_agg_ms": lat["avg_aggregation_ms"],
            "avg_anomaly_detect_ms": lat["avg_anomaly_detection_ms"],
            "per_sample_latency_ms": lat["avg_per_sample_latency_ms"],
        }

    master_rows: list[dict[str, Any]] = []
    for b in baselines:
        m = b["metrics"]
        master_rows.append(
            {
                "approach": b["model"], "category": "Centralized ML", "condition": "Clean (Centralized, Temporal)",
                "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
                "f1_score": m["f1_score"], "fpr": m["fpr"], "fnr": m["fnr"], "loss": m.get("loss"),
                "comm_raw_kb": 0.0, "comm_with_proto_kb": 0.0,
                "avg_agg_ms": 0.0, "avg_anomaly_detect_ms": 0.0,
                "per_sample_latency_ms": b["single_msg_latency_ms"],
            }
        )
    pick = lambda lst, name: next(r for r in lst if r["name"] == name)
    master_rows.append(_row_from_fl("Standard FL (FedAvg, Clean)", "Standard FL", pick(poison_results, "8c_fedavg_none"), "8c temporal, clean"))
    master_rows.append(_row_from_fl("Standard FL (FedAvg, Poisoned)", "Standard FL", pick(poison_results, "8c_fedavg_sign_flip"), "8c temporal, 2/8 sign-flip"))
    master_rows.append(_row_from_fl("Robust FL (Median, Poisoned)", "Robust FL", pick(poison_results, "8c_median_sign_flip"), "8c temporal, 2/8 sign-flip"))
    master_rows.append(_row_from_fl("Robust FL (Trimmed Mean, Poisoned)", "Robust FL", pick(poison_results, "8c_trimmed_mean_sign_flip"), "8c temporal, 2/8 sign-flip"))
    master_rows.append(_row_from_fl("Adaptive & Mobility FL (High SUMO)", "Adaptive & Mobility-Aware FL", pick(mob_results, "mob_high_adaptive_mobility_fl"), "High SUMO + 1/8 sign-flip"))
    master_rows.append(_row_from_fl("Adaptive & Mobility FL (Deploy)", "Adaptive & Mobility-Aware FL", _strip_model(deploy_res), "High SUMO + 1/8 sign-flip (12r/2ep)"))

    pd.DataFrame(master_rows).to_csv(OUT_DIR / "master_comparison.csv", index=False)
    _save_json(OUT_DIR / "centralized_baselines.json", baselines)
    _save_json(OUT_DIR / "member3_4client_results.json", m3_4c)
    _save_json(OUT_DIR / "poisoning_benchmark.json", poison_results)
    _save_json(OUT_DIR / "malicious_ratio_sweep.json", sweep_results)
    _save_json(OUT_DIR / "drift_adaptation_results.json", drift_results)
    _save_json(OUT_DIR / "drift_feature_snapshot.json", drift_snapshot)
    _save_json(OUT_DIR / "mobility_fl_results.json", mob_results)
    _save_json(OUT_DIR / "sumo_scenario_summaries.json", sumo_summaries)
    _save_json(OUT_DIR / "master_comparison.json", master_rows)

    all_client_alerts = [
        log for res in poison_results for log in res["client_anomaly_logs"]
        if log["flagged_suspicious"] or log.get("is_actually_malicious")
    ]
    pd.DataFrame(all_client_alerts).to_csv(OUT_DIR / "fl_client_alerts.csv", index=False)

    generate_charts(poison_results, sweep_results, drift_results, drift_snapshot, mob_results, master_rows)
    print(f"\nALL TEMPORAL EXPERIMENTS COMPLETED! Saved to: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
