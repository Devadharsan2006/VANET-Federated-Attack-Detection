"""Interactive Streamlit Dashboard for VANET Federated Attack Detection.

Displays all required Member 4 monitoring panels:
1. Overview & Global Model Comparison (Centralized vs Standard FL vs Robust FL vs Adaptive/Mobility FL)
2. FL Training Rounds & Model Poisoning Analysis (FedAvg vs Median vs Trimmed Mean)
3. Concept Drift & Adaptation (PSI/KS feature shift + Page-Hinkley performance monitor)
4. Vehicle Information & Mobility-Aware FL (Member 1 SUMO low/medium/high scenarios)
5. Normal/Malicious Classification, Attack Distribution & SUMO Replay
6. Suspicious Vehicle Alerts (SUMO Attack Alerts, Malicious FL Clients, Drift Alerts)
7. Live Classification Sandbox
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from federated_learning.models.temporal_mlp import TemporalMLPConfig, VANETTemporalMLP
from federated_learning.temporal_data import TEMPORAL_DIR, TEMPORAL_FEATURES, transform_temporal_matrix


EVAL_DIR = PROJECT_ROOT / "evaluation" / "results"
CHART_DIR = EVAL_DIR / "charts"
MODEL_DIR = EVAL_DIR / "models"
SCALER_PATH = TEMPORAL_DIR / "temporal_scaler.joblib"
XGB_PATH = MODEL_DIR / "xgb_temporal.joblib"
SUMO_DIR = PROJECT_ROOT / "sumo_simulation"

st.set_page_config(
    page_title="VANET Federated Attack Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 10px;
        padding: 12px 16px;
    }
    .alert-badge-high {
        background: #d93025; color: white; padding: 2px 8px;
        border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_json(path: Path):
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv(path: Path):
    if not path.is_file():
        return None
    return pd.read_csv(path)


@st.cache_data(ttl=30)
def load_all_results():
    return {
        "master": _load_csv(EVAL_DIR / "master_comparison.csv"),
        "poison": _load_json(EVAL_DIR / "poisoning_benchmark.json"),
        "sweep": _load_json(EVAL_DIR / "malicious_ratio_sweep.json"),
        "m3_4c": _load_json(EVAL_DIR / "member3_4client_results.json"),
        "drift": _load_json(EVAL_DIR / "drift_adaptation_results.json"),
        "drift_snap": _load_json(EVAL_DIR / "drift_feature_snapshot.json"),
        "mobility": _load_json(EVAL_DIR / "mobility_fl_results.json"),
        "sumo_summaries": _load_json(EVAL_DIR / "sumo_scenario_summaries.json"),
        "client_alerts": _load_csv(EVAL_DIR / "fl_client_alerts.csv"),
        "sumo_telemetry": _load_csv(EVAL_DIR / "live_sumo_telemetry.csv"),
        "sumo_rt_summary": _load_json(EVAL_DIR / "sumo_realtime_summary.json"),
    }


@st.cache_resource
def load_sandbox_models():
    models = {}
    scaler = joblib.load(SCALER_PATH) if SCALER_PATH.is_file() else None
    for name, fname in (
        ("Adaptive FL (Temporal Robust)", "adaptive_fl.pt"),
        ("Robust FL (Trimmed Mean)", "robust_fl.pt"),
        ("Standard FL (FedAvg)", "fedavg_fl.pt"),
        ("Centralized Temporal MLP", "centralized_temporal_mlp.pt"),
    ):
        p = MODEL_DIR / fname
        if p.is_file() and scaler is not None:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            m = VANETTemporalMLP(TemporalMLPConfig(**ckpt["model_config"]))
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            models[name] = ("mlp", m, scaler)
    if XGB_PATH.is_file():
        b = joblib.load(XGB_PATH)
        models["Centralized Temporal XGBoost"] = ("xgb", b["model"], b["features"])
    return models


def main():
    data = load_all_results()

    st.sidebar.title("🛡️ VANET FL Monitor")
    st.sidebar.caption("Robustness • Concept Drift • Mobility-Aware FL • SUMO")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview & Model Comparison",
            "FL Rounds & Poisoning",
            "Concept Drift & Adaptation",
            "Vehicles & Mobility-Aware FL",
            "Attack Detection & SUMO Replay",
            "Suspicious Vehicle Alerts",
            "Live Prediction Sandbox",
        ],
    )
    if st.sidebar.button("Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("**SUMO Status:** " + ("✅ Telemetry Loaded" if data["sumo_telemetry"] is not None else "⚠️ Run simulator"))
    st.sidebar.markdown("**FL Results:** " + ("✅ Loaded" if data["master"] is not None else "⚠️ Run experiments"))

    if data["master"] is None:
        st.error("Evaluation artifacts not found. Run `python evaluation/run_experiments.py` first.")
        return

    # ------------------------------------------------------------------
    # PAGE 1: Overview & Global Model Comparison
    # ------------------------------------------------------------------
    if page == "Overview & Model Comparison":
        st.title("VANET Federated Attack Detection — Evaluation Dashboard")
        st.caption("Integrated comparison: Centralized ML vs Standard FL (FedAvg) vs Robust FL (Median / Trimmed Mean) vs Adaptive & Mobility-Aware FL")

        master: pd.DataFrame = data["master"]
        best_fl = master[master["category"] == "Adaptive & Mobility-Aware FL"].sort_values("accuracy", ascending=False).iloc[0]
        poisoned_fa = master[master["approach"].str.contains("FedAvg, Poisoned", na=False)]
        robust_tm = master[master["approach"].str.contains("Trimmed Mean, Poisoned", na=False)]
        rt = data["sumo_rt_summary"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Adaptive FL Accuracy", f"{best_fl['accuracy']:.2%}", f"F1 {best_fl['f1_score']:.3f}")
        if len(poisoned_fa) and len(robust_tm):
            gain = robust_tm.iloc[0]["accuracy"] - poisoned_fa.iloc[0]["accuracy"]
            c2.metric("Robust vs Poisoned FedAvg", f"{robust_tm.iloc[0]['accuracy']:.2%}", f"{gain:+.2%}")
        else:
            c2.metric("Robust FL", "N/A")
        c3.metric("Comm Overhead (8c/8r)", f"{best_fl['comm_raw_kb']:.1f} KB", f"{best_fl['comm_with_proto_kb']:.1f} KB w/ proto")
        c4.metric("Inference Latency", f"{best_fl['per_sample_latency_ms']:.4f} ms", "per BSM msg")
        if rt:
            c5.metric("SUMO Alerts Raised", f"{rt['total_alerts_raised']:,}", f"{rt['malicious_vehicles']} attackers")
        else:
            c5.metric("SUMO Replay", "Ready", "Run script")

        st.subheader("Global Model Comparison Table")
        show_cols = [
            "approach", "category", "accuracy", "precision", "recall", "f1_score",
            "fpr", "fnr", "comm_raw_kb", "avg_agg_ms", "per_sample_latency_ms",
        ]
        st.dataframe(
            master[show_cols].style.format(
                {
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1_score": "{:.4f}",
                    "fpr": "{:.4f}",
                    "fnr": "{:.4f}",
                    "comm_raw_kb": "{:.1f}",
                    "avg_agg_ms": "{:.2f}",
                    "per_sample_latency_ms": "{:.5f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        col_l, col_r = st.columns(2)
        with col_l:
            melted = master.melt(
                id_vars="approach",
                value_vars=["accuracy", "precision", "recall", "f1_score"],
                var_name="Metric",
                value_name="Score",
            )
            fig = px.bar(
                melted, x="approach", y="Score", color="Metric", barmode="group",
                title="Classification Metrics Across All Approaches",
                range_y=[0, 1.05],
            )
            fig.update_layout(xaxis_tickangle=-25, height=430, legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)
        with col_r:
            fig2 = px.bar(
                master, x="approach", y=["comm_raw_kb", "comm_with_proto_kb"],
                barmode="group",
                title="Communication Overhead (KB) — Raw vs Protocol-Adjusted",
                labels={"value": "Kilobytes (KB)", "variable": "Estimate"},
            )
            fig2.update_layout(xaxis_tickangle=-25, height=430)
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Detection Latency Breakdown")
        l1, l2 = st.columns(2)
        with l1:
            fig_lat = px.bar(
                master, x="approach", y="per_sample_latency_ms", color="category",
                title="Per-Message Detection Latency (ms)",
                labels={"per_sample_latency_ms": "Latency (ms/msg)"},
            )
            fig_lat.update_layout(xaxis_tickangle=-25, height=360)
            st.plotly_chart(fig_lat, use_container_width=True)
        with l2:
            fig_agg = px.bar(
                master[master["comm_raw_kb"] > 0], x="approach", y="avg_agg_ms", color="category",
                title="Server Aggregation Time per Round (ms)",
                labels={"avg_agg_ms": "Aggregation Time (ms/round)"},
            )
            fig_agg.update_layout(xaxis_tickangle=-25, height=360)
            st.plotly_chart(fig_agg, use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 2: FL Training Rounds & Poisoning Analysis
    # ------------------------------------------------------------------
    elif page == "FL Rounds & Poisoning":
        st.title("FL Training Rounds & Model Poisoning Analysis")
        poison_list = data["poison"] or []
        sweep_list = data["sweep"] or []

        attack_choice = st.selectbox(
            "Select Attack Scenario (8 clients, 2 malicious = 25%)",
            ["none", "label_flip", "sign_flip", "gaussian_noise", "scaling"],
            index=2,
        )

        # Round curves for selected attack
        sel = [r for r in poison_list if r["name"].endswith(f"_{attack_choice}")]
        rows = []
        for r in sel:
            agg_name = r["config"]["aggregator"].replace("_", " ").title()
            for h in r["round_history"]:
                rows.append(
                    {
                        "Aggregator": agg_name,
                        "Round": h["round"],
                        "Accuracy": h["accuracy"],
                        "F1-Score": h["f1_score"],
                        "Recall": h["recall"],
                        "BCE Loss": h["global_loss"],
                        "Agg Time (ms)": h["aggregation_duration_ms"],
                    }
                )
        df_r = pd.DataFrame(rows)

        c1, c2 = st.columns(2)
        with c1:
            fig_acc = px.line(
                df_r, x="Round", y="Accuracy", color="Aggregator", markers=True,
                title=f"Global Accuracy per Round — Attack: {attack_choice}",
                range_y=[0, 1.0],
            )
            st.plotly_chart(fig_acc, use_container_width=True)
        with c2:
            fig_loss = px.line(
                df_r, x="Round", y="BCE Loss", color="Aggregator", markers=True,
                title=f"Global BCE Loss per Round — Attack: {attack_choice}",
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        # All-attacks summary + Malicious Ratio Sweep
        c3, c4 = st.columns(2)
        with c3:
            atk_rows = [
                {
                    "Attack": r["config"]["poisoning"]["attack_type"],
                    "Aggregator": r["config"]["aggregator"].replace("_", " ").title(),
                    "Accuracy": r["final_metrics"]["accuracy"],
                    "F1-Score": r["final_metrics"]["f1_score"],
                }
                for r in poison_list
            ]
            fig_atk = px.bar(
                pd.DataFrame(atk_rows), x="Attack", y="Accuracy", color="Aggregator",
                barmode="group", title="Final Accuracy Across All Poisoning Attacks",
                range_y=[0, 1.0],
            )
            st.plotly_chart(fig_atk, use_container_width=True)
        with c4:
            sw_rows = []
            for r in sweep_list:
                n_mal = len(r["config"]["poisoning"]["malicious_client_ids"])
                sw_rows.append(
                    {
                        "Malicious (%)": (n_mal / 8.0) * 100.0,
                        "Aggregator": r["config"]["aggregator"].replace("_", " ").title(),
                        "Accuracy": r["final_metrics"]["accuracy"],
                    }
                )
            fig_sw = px.line(
                pd.DataFrame(sw_rows), x="Malicious (%)", y="Accuracy", color="Aggregator",
                markers=True, title="Accuracy vs Malicious Client Ratio (Sign-Flip)",
                range_y=[0, 1.0],
            )
            st.plotly_chart(fig_sw, use_container_width=True)

        # Client Update Anomaly Analysis
        st.subheader("Client Update Anomaly Diagnostics (Update Norm & Cosine Similarity)")
        fed_sel = next((r for r in sel if r["config"]["aggregator"] == "fedavg"), None)
        if fed_sel and fed_sel.get("client_anomaly_logs"):
            df_ca = pd.DataFrame(fed_sel["client_anomaly_logs"])
            df_ca["Role"] = np.where(df_ca["is_actually_malicious"], "Malicious", "Honest")
            fig_ca = px.scatter(
                df_ca, x="cosine_similarity_to_median", y="update_l2_norm",
                color="Role", symbol="flagged_suspicious",
                hover_data=["round", "client_id", "anomaly_score", "flag_reason"],
                title=f"FL Client Update Geometry ({attack_choice}) — Norm vs Cosine Similarity to Median",
                color_discrete_map={"Malicious": "#E45756", "Honest": "#4C78A8"},
            )
            st.plotly_chart(fig_ca, use_container_width=True)

        # Member 3 4-client baseline tie-in
        if data["m3_4c"]:
            st.subheader("Member 3 Exact 4-Client Partition Verification")
            m3_rows = [
                {
                    "Experiment": r["name"],
                    "Distribution": r["config"]["distribution"].upper(),
                    "Aggregator": r["config"]["aggregator"],
                    "Attack": r["config"]["poisoning"]["attack_type"],
                    "Accuracy": r["final_metrics"]["accuracy"],
                    "Precision": r["final_metrics"]["precision"],
                    "Recall": r["final_metrics"]["recall"],
                    "F1-Score": r["final_metrics"]["f1_score"],
                }
                for r in data["m3_4c"]
            ]
            st.dataframe(pd.DataFrame(m3_rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 3: Concept Drift & Adaptation
    # ------------------------------------------------------------------
    elif page == "Concept Drift & Adaptation":
        st.title("Concept Drift Detection & Adaptive Retraining")
        drift_res = data["drift"] or []
        snap = data["drift_snap"]

        rows = []
        event_rows = []
        for r in drift_res:
            for h in r["round_history"]:
                rows.append(
                    {
                        "Strategy": r["name"],
                        "Round": h["round"],
                        "Accuracy": h["accuracy"],
                        "F1-Score": h["f1_score"],
                        "Mean PSI": h["mean_psi"],
                        "Page-Hinkley": h["page_hinkley_stat"],
                        "Adapted": h["adaptation_executed"],
                    }
                )
            for ev in r["drift_events"]:
                event_rows.append({"Strategy": r["name"], **ev})

        df_d = pd.DataFrame(rows)
        c1, c2 = st.columns(2)
        with c1:
            fig_da = px.line(
                df_d, x="Round", y="Accuracy", color="Strategy", markers=True,
                title="Accuracy Under Sudden VANET Drift (Onset = Round 5)",
                range_y=[0, 1.0],
            )
            fig_da.add_vline(x=5, line_dash="dash", annotation_text="Drift Onset")
            st.plotly_chart(fig_da, use_container_width=True)
        with c2:
            fig_df = px.line(
                df_d, x="Round", y="F1-Score", color="Strategy", markers=True,
                title="Attack F1-Score Under Sudden VANET Drift (Onset = Round 5)",
                range_y=[0, 1.0],
            )
            fig_df.add_vline(x=5, line_dash="dash", annotation_text="Drift Onset")
            st.plotly_chart(fig_df, use_container_width=True)

        if snap:
            st.subheader("Feature Distribution Shift (PSI & KS-Test Snapshot)")
            pf = snap["per_feature"]
            df_psi = pd.DataFrame([{"Feature": k, **v} for k, v in pf.items()]).sort_values("psi", ascending=True)
            fig_psi = px.bar(
                df_psi, x="psi", y="Feature", orientation="h", color="status",
                color_discrete_map={"drift": "#E45756", "warning": "#F58518", "stable": "#54A24B"},
                title="Population Stability Index (PSI) per Feature",
            )
            fig_psi.add_vline(x=0.10, line_dash="dot", annotation_text="Warning (0.10)")
            fig_psi.add_vline(x=0.25, line_dash="dash", annotation_text="Drift (0.25)")
            st.plotly_chart(fig_psi, use_container_width=True)
            st.dataframe(df_psi[["Feature", "psi", "ks_stat", "ks_pvalue", "mean_shift_z", "status"]], use_container_width=True, hide_index=True)

        if event_rows:
            st.subheader("Emitted Drift & Retraining Trigger Events")
            st.dataframe(pd.DataFrame(event_rows), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 4: Vehicles & Mobility-Aware FL
    # ------------------------------------------------------------------
    elif page == "Vehicles & Mobility-Aware FL":
        st.title("Vehicle Information & Mobility-Aware FL (SUMO Scenarios)")
        sums = data["sumo_summaries"] or {}
        mob_res = data["mobility"] or []

        if sums:
            df_sum = pd.DataFrame(list(sums.values()))
            st.subheader("Member 1 SUMO Traffic Scenarios Summary")
            cols = st.columns(3)
            for col, sc in zip(cols, ("low", "medium", "high")):
                if sc in sums:
                    s = sums[sc]
                    col.metric(
                        f"{sc.title()} Traffic Scenario",
                        f"{s['total_vehicles']} vehicles",
                        f"Conn {s['avg_connectivity_ratio']:.1%} | {s['v2v_messages']:,} V2V msgs",
                    )
            st.dataframe(df_sum, use_container_width=True, hide_index=True)

        if mob_res:
            st.subheader("Mobility-Aware FL Comparison Across Traffic Densities")
            mr_rows = [
                {
                    "Scenario": r["config"]["mobility_scenario"].title(),
                    "Mode": r["name"].split("_", 2)[2].replace("_", " ").title(),
                    "Accuracy": r["final_metrics"]["accuracy"],
                    "F1-Score": r["final_metrics"]["f1_score"],
                    "Avg Participation": float(np.mean([h["participation_rate"] for h in r["round_history"]])),
                    "Comm (KB)": r["communication"]["total_raw_bytes"] / 1024.0,
                }
                for r in mob_res
            ]
            df_mr = pd.DataFrame(mr_rows)
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(
                    px.bar(df_mr, x="Scenario", y="Accuracy", color="Mode", barmode="group", title="Accuracy by SUMO Traffic Density", range_y=[0, 1.0]),
                    use_container_width=True,
                )
            with c2:
                st.plotly_chart(
                    px.bar(df_mr, x="Scenario", y="Avg Participation", color="Mode", barmode="group", title="Average Client Participation Rate", range_y=[0, 1.05]),
                    use_container_width=True,
                )

        # Vehicle Explorer Table
        sc_pick = st.selectbox("Inspect Individual Vehicle Metrics", ["low", "medium", "high"], index=1)
        veh_df = _load_csv(EVAL_DIR / f"sumo_{sc_pick}_vehicle_metrics.csv")
        if veh_df is not None:
            st.subheader(f"Vehicle Connectivity & Stability Table — {sc_pick.title()} Traffic")
            c3, c4 = st.columns(2)
            with c3:
                fig_v = px.scatter(
                    veh_df, x="avg_neighbors", y="connectivity_ratio",
                    size="active_timesteps", color="stability_score",
                    hover_data=["vehicle_id", "avg_speed", "v2v_messages_sent"],
                    title="Vehicle Connectivity vs Neighbor Count",
                )
                st.plotly_chart(fig_v, use_container_width=True)
            with c4:
                fig_h = px.histogram(
                    veh_df, x="stability_score", nbins=15,
                    title="Distribution of Vehicle Link Stability Scores",
                )
                st.plotly_chart(fig_h, use_container_width=True)
            st.dataframe(veh_df.sort_values("stability_score", ascending=False), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # PAGE 5: Attack Detection & SUMO Replay
    # ------------------------------------------------------------------
    elif page == "Attack Detection & SUMO Replay":
        st.title("Normal / Malicious Classification, Attack Distribution & SUMO Replay")
        tel = data["sumo_telemetry"]
        rt = data["sumo_rt_summary"]

        if tel is None or rt is None:
            st.warning(
                "No live SUMO telemetry found yet. Run:\n\n"
                "```powershell\n"
                "python sumo_simulation/realtime_attack_detection.py --mode sumo --scenario medium\n"
                "```"
            )
            return

        m = rt["metrics"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("SUMO Model", rt["model_name"])
        k2.metric("Messages Processed", f"{rt['total_messages']:,}")
        k3.metric("Accuracy", f"{m['accuracy']:.2%}")
        k4.metric("Attack Recall", f"{m['recall']:.2%}")
        k5.metric("Avg Latency", f"{rt['avg_detection_latency_ms']:.3f} ms/veh")

        c1, c2 = st.columns(2)
        with c1:
            cls_counts = tel["classification_status"].value_counts().reset_index()
            cls_counts.columns = ["Status", "Count"]
            fig_cls = px.pie(
                cls_counts, names="Status", values="Count", hole=0.45,
                title="Normal vs Malicious Classification Breakdown",
                color="Status",
                color_discrete_map={
                    "TN_Normal": "#54A24B",
                    "TP_Detected_Attack": "#E45756",
                    "FN_Missed_Attack": "#F58518",
                    "FP_False_Alarm": "#EECA3B",
                },
            )
            st.plotly_chart(fig_cls, use_container_width=True)
        with c2:
            atk_dist = tel["attack_type"].value_counts().reset_index()
            atk_dist.columns = ["Attack Type", "Messages"]
            fig_ad = px.bar(
                atk_dist, x="Attack Type", y="Messages", color="Attack Type",
                title="Attack Type Distribution in SUMO Simulation",
            )
            fig_ad.update_layout(showlegend=False, xaxis_tickangle=-20)
            st.plotly_chart(fig_ad, use_container_width=True)

        # Confusion Matrix + Per-attack detection rate
        c3, c4 = st.columns(2)
        with c3:
            cm = np.array(m["confusion_matrix"])
            fig_cm = px.imshow(
                cm, text_auto=True, color_continuous_scale="Blues",
                x=["Pred Normal", "Pred Attack"], y=["True Normal", "True Attack"],
                title="SUMO Simulation Confusion Matrix",
            )
            st.plotly_chart(fig_cm, use_container_width=True)
        with c4:
            per_atk = rt.get("per_attack_detection", {})
            if per_atk:
                df_pa = pd.DataFrame([{"Attack": k, **v} for k, v in per_atk.items()])
                fig_pa = px.bar(
                    df_pa, x="Attack", y="detection_rate", color="detection_rate",
                    range_y=[0, 1.05], title="Detection Rate per Injected Attack Type",
                    color_continuous_scale="RdYlGn",
                )
                fig_pa.update_layout(xaxis_tickangle=-20)
                st.plotly_chart(fig_pa, use_container_width=True)

        # Interactive Timestep Replay Map
        st.subheader("Interactive SUMO Vehicle Position Replay")
        max_t = int(tel["timestamp"].max())
        min_t = int(tel["timestamp"].min())
        t_sel = st.slider("Simulation Timestep (seconds)", min_value=min_t, max_value=max_t, value=min(min_t + 35, max_t))
        frame = tel[tel["timestamp"] == float(t_sel)]
        fig_map = px.scatter(
            frame, x="true_x", y="true_y", color="classification_status",
            size="neighbors_in_range", size_max=18,
            hover_data=["vehicle_id", "attack_type", "true_speed", "claimed_speed", "attack_probability"],
            title=f"Vehicle Positions at t = {t_sel}s (3×3 SUMO Grid)",
            color_discrete_map={
                "TN_Normal": "#54A24B",
                "TP_Detected_Attack": "#E45756",
                "FN_Missed_Attack": "#F58518",
                "FP_False_Alarm": "#EECA3B",
            },
            range_x=[-20, 420], range_y=[-20, 420],
        )
        fig_map.update_layout(height=480)
        st.plotly_chart(fig_map, use_container_width=True)

    # ------------------------------------------------------------------
    # PAGE 6: Suspicious Vehicle Alerts
    # ------------------------------------------------------------------
    elif page == "Suspicious Vehicle Alerts":
        st.title("Suspicious Vehicle, FL Client & Concept Drift Alerts")
        tel = data["sumo_telemetry"]
        client_alerts = data["client_alerts"]

        tab1, tab2, tab3 = st.tabs(["🚨 SUMO Vehicle Alerts", "🤖 Suspicious FL Clients", "🌊 Concept Drift Events"])

        with tab1:
            if tel is not None:
                alerts = tel[tel["alert_raised"] == 1].copy()
                min_prob = st.slider("Minimum Attack Probability", 0.5, 1.0, 0.5, 0.05)
                alerts = alerts[alerts["attack_probability"] >= min_prob].sort_values(["attack_probability", "timestamp"], ascending=[False, True])
                st.metric("Active Suspicious Vehicle Alerts", f"{len(alerts):,}", f"{alerts['vehicle_id'].nunique()} unique vehicles")
                st.dataframe(
                    alerts[[
                        "timestamp", "vehicle_id", "attack_type", "classification_status",
                        "attack_probability", "true_speed", "claimed_speed", "neighbors_in_range", "detection_latency_ms",
                    ]].head(300),
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "Download Alerts CSV",
                    alerts.to_csv(index=False).encode("utf-8"),
                    "sumo_suspicious_vehicle_alerts.csv",
                    "text/csv",
                )
            else:
                st.info("Run the SUMO simulator to populate vehicle alerts.")

        with tab2:
            if client_alerts is not None:
                flagged_only = st.checkbox("Show only flagged clients", value=True)
                df_ca = client_alerts[client_alerts["flagged_suspicious"]] if flagged_only else client_alerts
                st.metric("Flagged FL Client Events", f"{len(df_ca):,}")
                st.dataframe(df_ca.head(300), use_container_width=True, hide_index=True)
            else:
                st.info("No FL client alert logs found.")

        with tab3:
            ev_all = [
                {"experiment": r["name"], **e}
                for r in (data["drift"] or [])
                for e in r.get("drift_events", [])
            ]
            if ev_all:
                st.dataframe(pd.DataFrame(ev_all), use_container_width=True, hide_index=True)
            else:
                st.info("No drift alerts logged.")

    # ------------------------------------------------------------------
    # PAGE 7: Live Classification Sandbox
    # ------------------------------------------------------------------
    elif page == "Live Prediction Sandbox":
        st.title("Live BSM Attack Classification Sandbox")
        st.caption("Adjust a vehicle's kinematic message or inject a spoofed attack and compare FL models against Centralized XGBoost in real time.")
        models = load_sandbox_models()
        if not models:
            st.warning("No trained models loaded.")
            return

        preset = st.radio(
            "Quick Preset",
            ["Normal Driving", "Speed Spoofing Attack", "Random Position Jump", "Ghost Sudden Stop"],
            horizontal=True,
        )
        defaults = {
            "Normal Driving": (12.5, 0.2, 12.4, 1.0, 90.0),
            "Speed Spoofing Attack": (42.0, 1.5, 12.5, 1.0, 90.0),
            "Random Position Jump": (12.5, 0.2, 195.0, 1.0, 90.0),
            "Ghost Sudden Stop": (0.0, -4.5, 13.0, 1.0, 90.0),
        }[preset]

        c1, c2, c3, c4, c5 = st.columns(5)
        spd_v = c1.number_input("Reported speed (m/s)", value=defaults[0])
        acc_v = c2.number_input("Reported accel (m/s²)", value=defaults[1])
        disp_v = c3.number_input("Position displacement (m)", value=defaults[2])
        dt_v = c4.number_input("Time delta dt (s)", value=defaults[3], min_value=0.1)
        hdg_v = c5.number_input("Heading (deg)", value=defaults[4], min_value=0.0, max_value=360.0)

        rad = np.radians(hdg_v)
        hedx, hedy = float(np.sin(rad)), float(np.cos(rad))
        spdx, spdy = spd_v * hedx, spd_v * hedy
        aclx, acly = acc_v * hedx, acc_v * hedy
        imp_spd = disp_v / max(dt_v, 1e-3)
        mismatch = abs(imp_spd - spd_v)
        spd_chg = abs(spd_v - imp_spd) * 0.1
        feat = np.array([[
            spdx, spdy, aclx, acly, hedx, hedy,
            abs(spd_v), abs(acc_v), np.hypot(hedx, hedy),
            dt_v, spd_chg, 0.0, disp_v, imp_spd, mismatch,
            0.0, abs(spd_chg) / max(dt_v, 0.1) - abs(acc_v), imp_spd / (abs(spd_v) + 0.5),
        ]], dtype=np.float64)

        out_rows = []
        for name, (kind, mdl, aux) in models.items():
            t0 = time.perf_counter()
            if kind == "mlp":
                scaled, _ = transform_temporal_matrix(feat, scaler=aux)
                with torch.no_grad():
                    prob = float(torch.sigmoid(mdl(torch.from_numpy(scaled))).item())
            else:
                prob = float(mdl.predict_proba(feat.astype(np.float32))[0, 1])
            lat_ms = (time.perf_counter() - t0) * 1000.0
            out_rows.append(
                {
                    "Model": name,
                    "Prediction": "🚨 ATTACK" if prob >= 0.5 else "✅ NORMAL",
                    "Attack Probability": f"{prob:.2%}",
                    "Inference Latency (ms)": f"{lat_ms:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(out_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
