
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import traci
import sumolib


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
SUMO_DIR = PROJECT_DIR / "sumo_simulation"

NETWORK_FILE = SUMO_DIR / "network.net.xml"
BASE_ROUTES_FILE = SUMO_DIR / "routes.rou.xml"

# Simulation settings
END_TIME = 120
COMMUNICATION_RANGE = 100.0

# Vehicles per route
SCENARIOS = {
    "low": 5,
    "medium": 10,
    "high": 20
}

MOBILITY_COLUMNS = [
    "timestamp",
    "vehicle_id",
    "x",
    "y",
    "speed",
    "acceleration",
    "heading"
]

V2V_COLUMNS = [
    "timestamp",
    "sender_id",
    "receiver_id",
    "distance_m",
    "sender_x",
    "sender_y",
    "sender_speed",
    "sender_acceleration",
    "sender_heading"
]


def create_scenario_routes(scenario, vehicles_per_route):

    tree = ET.parse(BASE_ROUTES_FILE)
    root = tree.getroot()

    for flow in root.findall("flow"):
        flow.set("number", str(vehicles_per_route))

    route_file = SUMO_DIR / f"{scenario}_traffic.rou.xml"

    tree.write(
        route_file,
        encoding="UTF-8",
        xml_declaration=True
    )

    return route_file


def run_scenario(scenario, vehicles_per_route):

    print("\n===================================")
    print("Starting", scenario.upper(), "TRAFFIC")
    print("===================================")

    route_file = create_scenario_routes(
        scenario,
        vehicles_per_route
    )

    mobility_records = []

    sumo_binary = sumolib.checkBinary("sumo")

    command = [
        sumo_binary,
        "-n", str(NETWORK_FILE),
        "-r", str(route_file),
        "--begin", "0",
        "--end", str(END_TIME),
        "--step-length", "1",
        "--no-step-log", "true"
    ]

    traci.start(command)

    try:

        while traci.simulation.getTime() < END_TIME:

            traci.simulationStep()

            timestamp = traci.simulation.getTime()

            vehicle_ids = traci.vehicle.getIDList()

            for vehicle_id in vehicle_ids:

                position = traci.vehicle.getPosition(vehicle_id)

                mobility_records.append({
                    "timestamp": timestamp,
                    "vehicle_id": vehicle_id,
                    "x": position[0],
                    "y": position[1],
                    "speed": traci.vehicle.getSpeed(vehicle_id),
                    "acceleration": traci.vehicle.getAcceleration(vehicle_id),
                    "heading": traci.vehicle.getAngle(vehicle_id)
                })

    finally:
        traci.close()

    # Save mobility data
    mobility_file = SUMO_DIR / f"{scenario}_traffic_mobility.csv"

    mobility_df = __import__("pandas").DataFrame(
        mobility_records,
        columns=MOBILITY_COLUMNS
    )

    mobility_df.to_csv(mobility_file, index=False)

    # Generate V2V messages
    v2v_messages = []

    for timestamp, group in mobility_df.groupby("timestamp"):

        vehicles = group.to_dict("records")

        for i in range(len(vehicles)):

            for j in range(i + 1, len(vehicles)):

                a = vehicles[i]
                b = vehicles[j]

                dx = a["x"] - b["x"]
                dy = a["y"] - b["y"]

                distance = math.sqrt(dx ** 2 + dy ** 2)

                if distance <= COMMUNICATION_RANGE:

                    # A -> B
                    v2v_messages.append({
                        "timestamp": timestamp,
                        "sender_id": a["vehicle_id"],
                        "receiver_id": b["vehicle_id"],
                        "distance_m": distance,
                        "sender_x": a["x"],
                        "sender_y": a["y"],
                        "sender_speed": a["speed"],
                        "sender_acceleration": a["acceleration"],
                        "sender_heading": a["heading"]
                    })

                    # B -> A
                    v2v_messages.append({
                        "timestamp": timestamp,
                        "sender_id": b["vehicle_id"],
                        "receiver_id": a["vehicle_id"],
                        "distance_m": distance,
                        "sender_x": b["x"],
                        "sender_y": b["y"],
                        "sender_speed": b["speed"],
                        "sender_acceleration": b["acceleration"],
                        "sender_heading": b["heading"]
                    })

    v2v_file = SUMO_DIR / f"{scenario}_traffic_v2v.csv"

    v2v_df = __import__("pandas").DataFrame(
        v2v_messages,
        columns=V2V_COLUMNS
    )

    v2v_df.to_csv(v2v_file, index=False)

    # Scenario summary
    print("\nScenario:", scenario.upper())
    print("Configured vehicles:", vehicles_per_route * 4)
    print("Vehicles observed:", mobility_df["vehicle_id"].nunique())
    print("Mobility records:", len(mobility_df))
    print("V2V messages:", len(v2v_df))
    print("Mobility CSV:", mobility_file)
    print("V2V CSV:", v2v_file)


# Run all three scenarios
for scenario, vehicles_per_route in SCENARIOS.items():

    run_scenario(scenario, vehicles_per_route)


print("\n===================================")
print("ALL TRAFFIC SCENARIOS COMPLETED!")
print("===================================")
