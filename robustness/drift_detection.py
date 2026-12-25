"""Concept drift detection (feature PSI/KS + performance Page-Hinkley) and adaptation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import ks_2samp


@dataclass(frozen=True)
class DriftEvent:
    """Structured alert emitted when data or model performance drift is detected."""

    step: int
    source: str  # "data_distribution", "performance", or "combined"
    severity: str  # "warning" or "drift"
    mean_psi: float
    max_psi: float
    drifted_features: list[str]
    accuracy: float | None
    f1_score: float | None
    loss: float | None
    page_hinkley_stat: float
    action_taken: str
    detection_latency_steps: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    num_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current 1D arrays.

    Standard interpretation:
    - PSI < 0.10: stable / negligible shift
    - 0.10 <= PSI < 0.25: moderate shift (warning)
    - PSI >= 0.25: significant shift (drift)
    """
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    if len(ref) < 2 or len(cur) < 2:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(ref, quantiles)
    edges = np.unique(edges)
    if len(edges) < 2:
        return 0.0

    # Expand outermost edges to capture out-of-range values
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_hist, _ = np.histogram(ref, bins=edges)
    cur_hist, _ = np.histogram(cur, bins=edges)

    ref_prop = np.clip(ref_hist / max(len(ref), 1), eps, 1.0)
    cur_prop = np.clip(cur_hist / max(len(cur), 1), eps, 1.0)
    return float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))


class FeatureDriftMonitor:
    """Monitors multivariate feature distribution drift using PSI and KS-test."""

    def __init__(
        self,
        reference_features: np.ndarray,
        feature_names: Sequence[str],
        psi_warning_threshold: float = 0.10,
        psi_drift_threshold: float = 0.25,
        ks_alpha: float = 0.01,
        ks_stat_threshold: float = 0.15,
        num_bins: int = 10,
        max_ref_samples: int = 10000,
    ):
        ref = np.asarray(reference_features, dtype=np.float64)
        if ref.ndim != 2 or ref.shape[1] != len(feature_names):
            raise ValueError("reference_features must align with feature_names")

        # Deterministic subsample keeps KS tests fast on 160k+ datasets
        if len(ref) > max_ref_samples:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(ref), size=max_ref_samples, replace=False)
            ref = ref[idx]

        self.reference = ref
        self.feature_names = list(feature_names)
        self.ref_means = np.mean(ref, axis=0)
        self.ref_stds = np.where(np.std(ref, axis=0) > 1e-12, np.std(ref, axis=0), 1.0)
        self.psi_warning_threshold = psi_warning_threshold
        self.psi_drift_threshold = psi_drift_threshold
        self.ks_alpha = ks_alpha
        self.ks_stat_threshold = ks_stat_threshold
        self.num_bins = num_bins

    def evaluate(self, current_features: np.ndarray) -> dict[str, Any]:
        cur = np.asarray(current_features, dtype=np.float64)
        if cur.ndim != 2 or cur.shape[1] != len(self.feature_names):
            raise ValueError("current_features must align with feature_names")

        per_feature: dict[str, dict[str, Any]] = {}
        drifted_features: list[str] = []
        warning_features: list[str] = []
        psi_values: list[float] = []

        for col_idx, name in enumerate(self.feature_names):
            ref_col = self.reference[:, col_idx]
            cur_col = cur[:, col_idx]
            psi = compute_psi(ref_col, cur_col, num_bins=self.num_bins)
            ks_stat, ks_p = ks_2samp(ref_col, cur_col)
            mean_shift_z = float(
                (np.mean(cur_col) - self.ref_means[col_idx]) / self.ref_stds[col_idx]
            )
            is_drift = (
                psi >= self.psi_drift_threshold
                or (ks_p < self.ks_alpha and ks_stat >= self.ks_stat_threshold)
            )
            is_warning = (not is_drift) and psi >= self.psi_warning_threshold
            if is_drift:
                drifted_features.append(name)
            elif is_warning:
                warning_features.append(name)
            psi_values.append(psi)
            per_feature[name] = {
                "psi": psi,
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "mean_shift_z": mean_shift_z,
                "ref_mean": float(self.ref_means[col_idx]),
                "cur_mean": float(np.mean(cur_col)),
                "status": "drift" if is_drift else ("warning" if is_warning else "stable"),
            }

        mean_psi = float(np.mean(psi_values))
        max_psi = float(np.max(psi_values))
        if len(drifted_features) >= 2 or max_psi >= self.psi_drift_threshold:
            overall_status = "drift"
        elif drifted_features or warning_features or mean_psi >= self.psi_warning_threshold:
            overall_status = "warning"
        else:
            overall_status = "stable"

        return {
            "status": overall_status,
            "mean_psi": mean_psi,
            "max_psi": max_psi,
            "drifted_features": drifted_features,
            "warning_features": warning_features,
            "drifted_feature_count": len(drifted_features),
            "per_feature": per_feature,
        }


class PerformanceDriftMonitor:
    """Monitors model performance degradation using Page-Hinkley + baseline drop."""

    def __init__(
        self,
        delta: float = 0.005,
        threshold: float = 0.08,
        accuracy_drop_threshold: float = 0.05,
        f1_drop_threshold: float = 0.06,
        loss_increase_threshold: float = 0.10,
        warmup_steps: int = 2,
    ):
        self.delta = delta
        self.threshold = threshold
        self.accuracy_drop_threshold = accuracy_drop_threshold
        self.f1_drop_threshold = f1_drop_threshold
        self.loss_increase_threshold = loss_increase_threshold
        self.warmup_steps = warmup_steps
        self.reset()

    def reset(self) -> None:
        self._error_history: list[float] = []
        self._baseline_acc: float | None = None
        self._baseline_f1: float | None = None
        self._baseline_loss: float | None = None
        self._cum_sum = 0.0
        self._min_cum_sum = 0.0

    def update(
        self,
        accuracy: float,
        f1_score: float,
        loss: float,
    ) -> dict[str, Any]:
        error = 1.0 - float(accuracy)
        self._error_history.append(error)
        running_mean = float(np.mean(self._error_history))

        if len(self._error_history) <= self.warmup_steps:
            self._baseline_acc = (
                float(accuracy)
                if self._baseline_acc is None
                else max(self._baseline_acc, float(accuracy))
            )
            self._baseline_f1 = (
                float(f1_score)
                if self._baseline_f1 is None
                else max(self._baseline_f1, float(f1_score))
            )
            self._baseline_loss = (
                float(loss)
                if self._baseline_loss is None
                else min(self._baseline_loss, float(loss))
            )
            return {
                "status": "warmup",
                "page_hinkley_stat": 0.0,
                "accuracy_drop": 0.0,
                "f1_drop": 0.0,
                "loss_increase": 0.0,
            }

        self._cum_sum += error - running_mean - self.delta
        self._min_cum_sum = min(self._min_cum_sum, self._cum_sum)
        ph_stat = float(self._cum_sum - self._min_cum_sum)

        acc_drop = float((self._baseline_acc or accuracy) - accuracy)
        f1_drop = float((self._baseline_f1 or f1_score) - f1_score)
        loss_inc = float(loss - (self._baseline_loss or loss))

        is_drift = (
            ph_stat >= self.threshold
            or acc_drop >= self.accuracy_drop_threshold
            or f1_drop >= self.f1_drop_threshold
            or loss_inc >= self.loss_increase_threshold
        )
        is_warning = (not is_drift) and (
            ph_stat >= 0.5 * self.threshold
            or acc_drop >= 0.5 * self.accuracy_drop_threshold
            or f1_drop >= 0.5 * self.f1_drop_threshold
        )
        return {
            "status": "drift" if is_drift else ("warning" if is_warning else "stable"),
            "page_hinkley_stat": ph_stat,
            "accuracy_drop": acc_drop,
            "f1_drop": f1_drop,
            "loss_increase": loss_inc,
        }


class DriftAdaptationController:
    """Fuses feature & performance drift monitors and decides when to adapt."""

    def __init__(
        self,
        reference_features: np.ndarray,
        feature_names: Sequence[str],
        cooldown_steps: int = 2,
        psi_drift_threshold: float = 0.25,
        accuracy_drop_threshold: float = 0.05,
        known_drift_onset_step: int | None = None,
    ):
        self.feature_monitor = FeatureDriftMonitor(
            reference_features,
            feature_names,
            psi_drift_threshold=psi_drift_threshold,
        )
        self.performance_monitor = PerformanceDriftMonitor(
            accuracy_drop_threshold=accuracy_drop_threshold,
        )
        self.cooldown_steps = cooldown_steps
        self.known_drift_onset_step = known_drift_onset_step
        self._last_adapt_step = -10_000
        self.events: list[DriftEvent] = []
        self._first_detection_recorded = False

    def check_and_decide(
        self,
        step: int,
        current_features: np.ndarray,
        accuracy: float | None = None,
        f1_score: float | None = None,
        loss: float | None = None,
        enable_adaptation: bool = True,
    ) -> dict[str, Any]:
        feat_report = self.feature_monitor.evaluate(current_features)
        perf_report = (
            self.performance_monitor.update(accuracy, f1_score, loss)
            if accuracy is not None and f1_score is not None and loss is not None
            else {"status": "skipped", "page_hinkley_stat": 0.0, "accuracy_drop": 0.0, "f1_drop": 0.0, "loss_increase": 0.0}
        )

        feat_drift = feat_report["status"] == "drift"
        perf_drift = perf_report["status"] == "drift"
        combined_drift = feat_drift or perf_drift
        should_adapt = bool(
            enable_adaptation
            and combined_drift
            and (step - self._last_adapt_step) >= self.cooldown_steps
        )

        action = "none"
        if should_adapt:
            action = "retrain_and_adapt"
            self._last_adapt_step = step
            # Update reference after adaptation so monitor tracks post-drift stability
            self.feature_monitor = FeatureDriftMonitor(
                current_features,
                self.feature_monitor.feature_names,
                psi_drift_threshold=self.feature_monitor.psi_drift_threshold,
            )
            self.performance_monitor.reset()
        elif combined_drift:
            action = "alert_only"

        if combined_drift or feat_report["status"] == "warning" or perf_report["status"] == "warning":
            source = (
                "combined"
                if feat_drift and perf_drift
                else ("data_distribution" if feat_drift else ("performance" if perf_drift else "data_distribution"))
            )
            latency = None
            if (
                combined_drift
                and not self._first_detection_recorded
                and self.known_drift_onset_step is not None
                and step >= self.known_drift_onset_step
            ):
                latency = int(step - self.known_drift_onset_step)
                self._first_detection_recorded = True

            self.events.append(
                DriftEvent(
                    step=step,
                    source=source,
                    severity="drift" if combined_drift else "warning",
                    mean_psi=feat_report["mean_psi"],
                    max_psi=feat_report["max_psi"],
                    drifted_features=feat_report["drifted_features"],
                    accuracy=accuracy,
                    f1_score=f1_score,
                    loss=loss,
                    page_hinkley_stat=perf_report["page_hinkley_stat"],
                    action_taken=action,
                    detection_latency_steps=latency,
                )
            )

        return {
            "step": step,
            "feature_drift": feat_report,
            "performance_drift": perf_report,
            "drift_detected": combined_drift,
            "should_adapt": should_adapt,
            "action_taken": action,
        }
