"""Mobility-aware FL participation and connectivity evaluation using Member 1's SUMO CSVs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUMO_DIR = PROJECT_ROOT / "sumo_simulation"
VALID_SCENARIOS = ("low", "medium", "high")


@dataclass(frozen=True)
class SUMOMobilityProfile:
    scenario: str
    mobility_df: pd.DataFrame
    v2v_df: pd.DataFrame
    vehicle_metrics_df: pd.DataFrame
    summary: dict[str, Any]


def load_sumo_scenario(
    scenario: str,
    sumo_dir: str | Path | None = None,
) -> SUMOMobilityProfile:
    """Load Member 1's SUMO mobility and V2V CSVs and derive per-vehicle connectivity metrics."""
    if scenario not in VALID_SCENARIOS:
        raise ValueError(f"scenario must be one of {VALID_SCENARIOS}; got {scenario!r}")

    base = Path(sumo_dir) if sumo_dir is not None else SUMO_DIR
    mobility_path = base / f"{scenario}_traffic_mobility.csv"
    v2v_path = base / f"{scenario}_traffic_v2v.csv"
    if not mobility_path.is_file() or not v2v_path.is_file():
        raise FileNotFoundError(
            f"SUMO CSVs missing for {scenario!r}: {mobility_path}, {v2v_path}"
        )

    mob = pd.read_csv(mobility_path)
    v2v = pd.read_csv(v2v_path)
    total_sim_steps = float(mob["timestamp"].nunique())

    # Aggregate V2V connectivity per vehicle
    if len(v2v) > 0:
        sent_per_step = v2v.groupby(["sender_id", "timestamp"]).size().rename("neighbors")
        neighbor_stats = sent_per_step.groupby("sender_id").agg(
            connected_timesteps="count",
            avg_neighbors="mean",
            max_neighbors="max",
        )
        unique_peers = v2v.groupby("sender_id")["receiver_id"].nunique().rename("unique_neighbors")
        avg_dist = v2v.groupby("sender_id")["distance_m"].mean().rename("avg_link_distance_m")
        total_msgs = v2v.groupby("sender_id").size().rename("v2v_messages_sent")
    else:
        neighbor_stats = pd.DataFrame()
        unique_peers = pd.Series(dtype=float, name="unique_neighbors")
        avg_dist = pd.Series(dtype=float, name="avg_link_distance_m")
        total_msgs = pd.Series(dtype=float, name="v2v_messages_sent")

    veh = mob.groupby("vehicle_id").agg(
        active_timesteps=("timestamp", "count"),
        first_seen=("timestamp", "min"),
        last_seen=("timestamp", "max"),
        avg_speed=("speed", "mean"),
        max_speed=("speed", "max"),
        avg_abs_accel=("acceleration", lambda s: float(np.mean(np.abs(s)))),
    )
    veh = veh.join(neighbor_stats, how="left").join(unique_peers, how="left").join(avg_dist, how="left").join(total_msgs, how="left")
    veh = veh.fillna(0.0)
    veh["participation_ratio"] = veh["active_timesteps"] / max(total_sim_steps, 1.0)
    veh["connectivity_ratio"] = veh["connected_timesteps"] / np.maximum(veh["active_timesteps"], 1.0)
    # Link stability proxy: vehicles with longer connected windows and lower relative distance
    max_avg_neighbors = max(float(veh["avg_neighbors"].max()), 1.0)
    veh["stability_score"] = (
        0.40 * veh["participation_ratio"]
        + 0.40 * veh["connectivity_ratio"]
        + 0.20 * (veh["avg_neighbors"] / max_avg_neighbors)
    ).clip(0.0, 1.0)
    veh = veh.reset_index()

    summary = compute_mobility_summary(scenario, mob, v2v, veh)
    return SUMOMobilityProfile(
        scenario=scenario,
        mobility_df=mob,
        v2v_df=v2v,
        vehicle_metrics_df=veh,
        summary=summary,
    )


def compute_mobility_summary(
    scenario: str,
    mob: pd.DataFrame,
    v2v: pd.DataFrame,
    veh: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "scenario": scenario,
        "total_vehicles": int(mob["vehicle_id"].nunique()),
        "mobility_records": int(len(mob)),
        "v2v_messages": int(len(v2v)),
        "sim_start_s": float(mob["timestamp"].min()),
        "sim_end_s": float(mob["timestamp"].max()),
        "avg_active_duration_s": float(veh["active_timesteps"].mean()),
        "avg_speed_mps": float(mob["speed"].mean()),
        "avg_neighbors_per_vehicle": float(veh["avg_neighbors"].mean()),
        "max_neighbors_observed": int(veh["max_neighbors"].max()),
        "avg_connectivity_ratio": float(veh["connectivity_ratio"].mean()),
        "avg_participation_ratio": float(veh["participation_ratio"].mean()),
        "avg_link_distance_m": float(v2v["distance_m"].mean()) if len(v2v) else 0.0,
        "avg_stability_score": float(veh["stability_score"].mean()),
        "dropout_risk_ratio": float(1.0 - veh["connectivity_ratio"].mean()),
    }


def build_mobility_round_schedule(
    profile: SUMOMobilityProfile,
    num_clients: int,
    num_rounds: int,
    min_active_ratio: float = 0.05,
    connectivity_threshold: float = 0.25,
    mobility_aware: bool = True,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Map SUMO vehicle clusters to FL rounds with real connectivity-driven availability.

    Divides the SUMO simulation timeline into ``num_rounds`` non-overlapping time
    windows and assigns vehicles deterministically to ``num_clients`` clusters.
    For each round, computes each cluster's active vehicle ratio, V2V neighbor
    density, connectivity ratio, dropout/staleness indicator, and trust weight.
    """
    mob = profile.mobility_df
    v2v = profile.v2v_df
    all_vehicles = sorted(mob["vehicle_id"].unique())
    vehicle_to_cluster = {
        vid: idx % num_clients for idx, vid in enumerate(all_vehicles)
    }

    t_min = float(mob["timestamp"].min())
    t_max = float(mob["timestamp"].max())
    window_edges = np.linspace(t_min, t_max + 1e-6, num_rounds + 1)
    rng = np.random.default_rng(random_seed)

    # Precompute connected vehicle-timestamps for fast lookup
    if len(v2v) > 0:
        conn_counts = (
            v2v.groupby(["timestamp", "sender_id"])
            .size()
            .rename("degree")
            .reset_index()
        )
        mob_conn = mob.merge(
            conn_counts,
            left_on=["timestamp", "vehicle_id"],
            right_on=["timestamp", "sender_id"],
            how="left",
        )
        mob_conn["degree"] = mob_conn["degree"].fillna(0.0)
    else:
        mob_conn = mob.copy()
        mob_conn["degree"] = 0.0
    mob_conn["cluster_id"] = mob_conn["vehicle_id"].map(vehicle_to_cluster)

    schedule: list[dict[str, Any]] = []
    for round_idx in range(1, num_rounds + 1):
        start_t = float(window_edges[round_idx - 1])
        end_t = float(window_edges[round_idx])
        win = mob_conn[(mob_conn["timestamp"] >= start_t) & (mob_conn["timestamp"] < end_t)]
        win_steps = max(int(win["timestamp"].nunique()), 1)

        cluster_stats: dict[int, dict[str, Any]] = {}
        participating: list[int] = []
        trust_weights: dict[int, float] = {}

        for cid in range(num_clients):
            c_rows = win[win["cluster_id"] == cid]
            cluster_size = sum(1 for v, c in vehicle_to_cluster.items() if c == cid)
            possible_obs = max(cluster_size * win_steps, 1)
            active_ratio = float(len(c_rows) / possible_obs)
            conn_ratio = float((c_rows["degree"] > 0).mean()) if len(c_rows) > 0 else 0.0
            avg_degree = float(c_rows["degree"].mean()) if len(c_rows) > 0 else 0.0
            avg_speed = float(c_rows["speed"].mean()) if len(c_rows) > 0 else 0.0

            # Reliability combines active presence and V2V link connectivity
            reliability = 0.50 * min(active_ratio * 1.4, 1.0) + 0.50 * conn_ratio
            # Slight stochastic packet-loss proxy driven by inverse connectivity
            if mobility_aware:
                available = (active_ratio >= min_active_ratio) and (
                    reliability >= connectivity_threshold or rng.random() < reliability
                )
            else:
                # Non-mobility-aware FL experiences random dropouts inversely tied to connectivity
                available = (len(c_rows) > 0) and (rng.random() < max(0.35, conn_ratio))

            cluster_stats[cid] = {
                "cluster_id": cid,
                "active_observations": int(len(c_rows)),
                "active_ratio": active_ratio,
                "connectivity_ratio": conn_ratio,
                "avg_neighbors": avg_degree,
                "avg_speed_mps": avg_speed,
                "reliability_score": float(np.clip(reliability, 0.0, 1.0)),
                "available": bool(available),
            }
            if available:
                participating.append(cid)
                trust_weights[cid] = float(max(reliability, 0.1))

        # Safety fallback: guarantee at least 1 client if window is extremely sparse
        if not participating:
            best_cid = max(cluster_stats, key=lambda c: cluster_stats[c]["reliability_score"])
            participating = [best_cid]
            cluster_stats[best_cid]["available"] = True
            trust_weights[best_cid] = float(max(cluster_stats[best_cid]["reliability_score"], 0.1))

        # Normalize trust weights across participating clients
        w_sum = sum(trust_weights.values())
        norm_weights = {cid: float(w / w_sum) for cid, w in trust_weights.items()}

        schedule.append(
            {
                "round": round_idx,
                "window_start_s": start_t,
                "window_end_s": end_t,
                "scenario": profile.scenario,
                "participating_clients": sorted(participating),
                "dropped_clients": sorted(c for c in range(num_clients) if c not in participating),
                "participation_rate": float(len(participating) / num_clients),
                "avg_connectivity_ratio": float(
                    np.mean([cluster_stats[c]["connectivity_ratio"] for c in range(num_clients)])
                ),
                "avg_neighbors": float(
                    np.mean([cluster_stats[c]["avg_neighbors"] for c in range(num_clients)])
                ),
                "trust_weights": norm_weights,
                "clusters": cluster_stats,
            }
        )

    return schedule
