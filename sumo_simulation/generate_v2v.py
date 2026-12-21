
import pandas as pd
import math
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

MOBILITY_FILE = PROJECT_DIR / "sumo_simulation" / "mobility_data.csv"
OUTPUT_FILE = PROJECT_DIR / "sumo_simulation" / "v2v_messages.csv"

# Provisional communication range in metres
COMMUNICATION_RANGE = 100.0

df = pd.read_csv(MOBILITY_FILE)

messages = []

for timestamp, group in df.groupby("timestamp"):

    vehicles = group.to_dict("records")

    for i in range(len(vehicles)):

        for j in range(i + 1, len(vehicles)):

            vehicle_a = vehicles[i]
            vehicle_b = vehicles[j]

            dx = vehicle_a["x"] - vehicle_b["x"]
            dy = vehicle_a["y"] - vehicle_b["y"]

            distance = math.sqrt(dx**2 + dy**2)

            if distance <= COMMUNICATION_RANGE:

                # A sends to B
                messages.append({
                    "timestamp": timestamp,
                    "sender_id": vehicle_a["vehicle_id"],
                    "receiver_id": vehicle_b["vehicle_id"],
                    "distance_m": distance,
                    "sender_x": vehicle_a["x"],
                    "sender_y": vehicle_a["y"],
                    "sender_speed": vehicle_a["speed"],
                    "sender_acceleration": vehicle_a["acceleration"],
                    "sender_heading": vehicle_a["heading"]
                })

                # B sends to A
                messages.append({
                    "timestamp": timestamp,
                    "sender_id": vehicle_b["vehicle_id"],
                    "receiver_id": vehicle_a["vehicle_id"],
                    "distance_m": distance,
                    "sender_x": vehicle_b["x"],
                    "sender_y": vehicle_b["y"],
                    "sender_speed": vehicle_b["speed"],
                    "sender_acceleration": vehicle_b["acceleration"],
                    "sender_heading": vehicle_b["heading"]
                })

columns = [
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

v2v_df = pd.DataFrame(messages, columns=columns)

v2v_df.to_csv(OUTPUT_FILE, index=False)

print("\nV2V message generation completed!")
print("Communication range:", COMMUNICATION_RANGE, "metres")
print("Total V2V messages:", len(v2v_df))
print("Unique senders:", v2v_df["sender_id"].nunique())
print("Unique receivers:", v2v_df["receiver_id"].nunique())
print("Output file:", OUTPUT_FILE)
