"""Robustness, poisoning, drift adaptation, and mobility-aware FL modules."""

from robustness.aggregators import (
    AdaptiveRobustAggregator,
    CoordinateMedianAggregator,
    TrimmedMeanAggregator,
    aggregate_coordinate_median,
    aggregate_trimmed_mean,
    aggregate_weighted_trimmed_mean,
    get_aggregator,
)
from robustness.drift_detection import (
    DriftAdaptationController,
    DriftEvent,
    FeatureDriftMonitor,
    PerformanceDriftMonitor,
    compute_psi,
)
from robustness.mobility_aware import (
    SUMOMobilityProfile,
    build_mobility_round_schedule,
    compute_mobility_summary,
    load_sumo_scenario,
)
from robustness.poisoning import (
    ATTACK_TYPES,
    MaliciousClientConfig,
    analyze_client_updates,
    apply_data_poisoning,
    apply_model_poisoning,
)

__all__ = [
    "ATTACK_TYPES",
    "AdaptiveRobustAggregator",
    "CoordinateMedianAggregator",
    "DriftAdaptationController",
    "DriftEvent",
    "FeatureDriftMonitor",
    "MaliciousClientConfig",
    "PerformanceDriftMonitor",
    "SUMOMobilityProfile",
    "TrimmedMeanAggregator",
    "aggregate_coordinate_median",
    "aggregate_trimmed_mean",
    "aggregate_weighted_trimmed_mean",
    "analyze_client_updates",
    "apply_data_poisoning",
    "apply_model_poisoning",
    "build_mobility_round_schedule",
    "compute_mobility_summary",
    "compute_psi",
    "get_aggregator",
    "load_sumo_scenario",
]
