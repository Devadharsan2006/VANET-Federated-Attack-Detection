"""Unit tests for poisoning, robust aggregation, concept drift, and mobility-aware FL."""

from __future__ import annotations

import numpy as np
import pytest

from robustness.aggregators import (
    aggregate_coordinate_median,
    aggregate_trimmed_mean,
    aggregate_weighted_trimmed_mean,
)
from robustness.drift_detection import (
    DriftAdaptationController,
    FeatureDriftMonitor,
    PerformanceDriftMonitor,
    compute_psi,
)
from robustness.mobility_aware import build_mobility_round_schedule, load_sumo_scenario
from robustness.poisoning import (
    MaliciousClientConfig,
    analyze_client_updates,
    apply_data_poisoning,
    apply_model_poisoning,
)


def test_coordinate_median_resists_byzantine_outlier():
    honest = [
        {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
        {"w": np.array([1.1, 2.1, 2.9], dtype=np.float32)},
        {"w": np.array([0.9, 1.9, 3.1], dtype=np.float32)},
        {"w": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
    ]
    malicious = {"w": np.array([1000.0, -500.0, 999.0], dtype=np.float32)}
    updates = honest + [malicious]
    res = aggregate_coordinate_median(updates, [100] * 5)
    assert np.allclose(res["w"], [1.0, 2.0, 3.0], atol=0.15)


def test_trimmed_mean_removes_extreme_tails():
    updates = [
        {"w": np.array([-100.0, 100.0], dtype=np.float32)},
        {"w": np.array([1.0, 2.0], dtype=np.float32)},
        {"w": np.array([1.2, 2.2], dtype=np.float32)},
        {"w": np.array([0.8, 1.8], dtype=np.float32)},
        {"w": np.array([500.0, -500.0], dtype=np.float32)},
    ]
    res = aggregate_trimmed_mean(updates, [10] * 5, trim_ratio=0.2)
    assert np.allclose(res["w"], [1.0, 2.0], atol=0.05)


def test_weighted_trimmed_mean_respects_trust_weights():
    updates = [
        {"w": np.array([-999.0], dtype=np.float32)},
        {"w": np.array([1.0], dtype=np.float32)},
        {"w": np.array([2.0], dtype=np.float32)},
        {"w": np.array([999.0], dtype=np.float32)},
    ]
    res = aggregate_weighted_trimmed_mean(
        updates, [10] * 4, trust_weights=[0.5, 0.9, 0.1, 0.5], trim_ratio=0.25
    )
    assert np.allclose(res["w"], [1.1], atol=1e-5)


def test_poisoning_modes_and_anomaly_detection():
    g = {"w": np.zeros(10, dtype=np.float32)}
    honest = {"w": np.ones(10, dtype=np.float32) * 0.1}

    # Label flip
    y_flip, flipped = apply_data_poisoning(
        np.array([0, 1, 0, 1]),
        MaliciousClientConfig(malicious_client_ids=(0,), attack_type="label_flip"),
        client_id=0,
        round_idx=1,
    )
    assert flipped is True
    assert np.array_equal(y_flip, [1, 0, 1, 0])

    # Sign flip
    sf_cfg = MaliciousClientConfig(malicious_client_ids=(0,), attack_type="sign_flip", intensity=6.0)
    poisoned, is_p = apply_model_poisoning(honest, g, sf_cfg, client_id=0, round_idx=1)
    assert is_p is True
    assert np.allclose(poisoned["w"], -0.6)

    # Anomaly detection should catch the sign-flipped client among honest peers
    updates = [poisoned] + [honest for _ in range(5)]
    report = analyze_client_updates(
        list(range(6)), updates, g, ground_truth_malicious=[True] + [False] * 5
    )
    assert report[0]["flagged_suspicious"] is True
    assert report[0]["cosine_similarity_to_median"] < 0
    assert all(not r["flagged_suspicious"] for r in report[1:])


def test_drift_detection_and_adaptation_trigger():
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=(1000, 3))
    shifted = rng.normal(2.2, 1.0, size=(500, 3))

    assert compute_psi(ref[:, 0], ref[:, 0]) < 0.01
    assert compute_psi(ref[:, 0], shifted[:, 0]) > 0.25

    fm = FeatureDriftMonitor(ref, ["f1", "f2", "f3"])
    assert fm.evaluate(ref)["status"] == "stable"
    assert fm.evaluate(shifted)["status"] == "drift"

    pm = PerformanceDriftMonitor(warmup_steps=2, accuracy_drop_threshold=0.05)
    assert pm.update(0.82, 0.70, 0.45)["status"] == "warmup"
    assert pm.update(0.83, 0.71, 0.44)["status"] == "warmup"
    assert pm.update(0.65, 0.50, 0.78)["status"] == "drift"

    ctrl = DriftAdaptationController(ref, ["f1", "f2", "f3"], known_drift_onset_step=3)
    res_ok = ctrl.check_and_decide(1, ref, accuracy=0.82, f1_score=0.70, loss=0.45)
    assert not res_ok["should_adapt"]
    res_drift = ctrl.check_and_decide(3, shifted, accuracy=0.65, f1_score=0.50, loss=0.78)
    assert res_drift["drift_detected"] is True
    assert res_drift["should_adapt"] is True
    assert res_drift["action_taken"] == "retrain_and_adapt"


def test_sumo_mobility_loader_and_schedule():
    prof = load_sumo_scenario("low")
    assert prof.summary["total_vehicles"] == 20
    assert prof.summary["mobility_records"] == 1270
    sched = build_mobility_round_schedule(prof, num_clients=4, num_rounds=5, mobility_aware=True)
    assert len(sched) == 5
    for r in sched:
        assert len(r["participating_clients"]) >= 1
        assert abs(sum(r["trust_weights"].values()) - 1.0) < 1e-6
