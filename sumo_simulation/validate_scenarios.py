
import pandas as pd
from pathlib import Path

SUMO_DIR = Path(__file__).resolve().parent

SCENARIOS = {
    "low": 20,
    "medium": 40,
    "high": 80
}

for scenario, expected_vehicles in SCENARIOS.items():

    print("\n" + "=" * 45)
    print(scenario.upper(), "TRAFFIC VALIDATION")
    print("=" * 45)

    mobility_file = SUMO_DIR / f"{scenario}_traffic_mobility.csv"
    v2v_file = SUMO_DIR / f"{scenario}_traffic_v2v.csv"

    mobility = pd.read_csv(mobility_file)
    v2v = pd.read_csv(v2v_file)

    # Mobility validation
    unique_vehicles = mobility["vehicle_id"].nunique()
    mobility_missing = mobility.isnull().sum().sum()

    print("\nMOBILITY DATA")
    print("Rows:", len(mobility))
    print("Unique vehicles:", unique_vehicles)
    print("Missing values:", mobility_missing)
    print("Duplicate vehicle-timestamp records:",
          mobility.duplicated(["timestamp", "vehicle_id"]).sum())

    # V2V validation
    v2v_missing = v2v.isnull().sum().sum()

    print("\nV2V DATA")
    print("Rows:", len(v2v))
    print("Unique senders:", v2v["sender_id"].nunique())
    print("Unique receivers:", v2v["receiver_id"].nunique())
    print("Missing values:", v2v_missing)
    print("Self-messages:",
          (v2v["sender_id"] == v2v["receiver_id"]).sum())

    if len(v2v) > 0:
        print("Maximum communication distance:",
              round(v2v["distance_m"].max(), 2), "metres")
        print("Messages beyond 100m:",
              (v2v["distance_m"] > 100).sum())

    # Basic checks
    assert unique_vehicles == expected_vehicles, \
        "Unexpected vehicle count"

    assert mobility_missing == 0, \
        "Missing values in mobility data"

    assert v2v_missing == 0, \
        "Missing values in V2V data"

    assert mobility.duplicated(
        ["timestamp", "vehicle_id"]
    ).sum() == 0, "Duplicate mobility records found"

    assert (v2v["sender_id"] == v2v["receiver_id"]).sum() == 0, \
        "Self-messages found"

    if len(v2v) > 0:
        assert (v2v["distance_m"] <= 100).all(), \
            "Communication range exceeded"

    print("\nRESULT: PASSED")

print("\nALL THREE SCENARIOS VALIDATED SUCCESSFULLY!")
