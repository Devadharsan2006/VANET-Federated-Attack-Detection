
import os
import csv
import traci
import sumolib
from pathlib import Path

# Find the project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# SUMO configuration and output paths
CONFIG_FILE = PROJECT_DIR / "sumo_simulation" / "simulation.sumocfg"
OUTPUT_FILE = PROJECT_DIR / "sumo_simulation" / "mobility_data.csv"

# Simulation settings
END_TIME = 120

# Make sure SUMO resolves paths from the project root
os.chdir(PROJECT_DIR)

# Locate SUMO binary
sumo_binary = sumolib.checkBinary("sumo")

# Start SUMO using TraCI
traci.start([
    sumo_binary,
    "-c", str(CONFIG_FILE),
    "--no-step-log", "true"
])

# CSV columns
fieldnames = [
    "timestamp",
    "vehicle_id",
    "x",
    "y",
    "speed",
    "acceleration",
    "heading"
]

total_records = 0

try:
    with open(OUTPUT_FILE, "w", newline="") as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames
        )

        writer.writeheader()

        # Run simulation one timestep at a time
        while traci.simulation.getTime() < END_TIME:

            traci.simulationStep()

            timestamp = traci.simulation.getTime()

            # Get all currently active vehicles
            vehicle_ids = traci.vehicle.getIDList()

            for vehicle_id in vehicle_ids:

                position = traci.vehicle.getPosition(vehicle_id)

                speed = traci.vehicle.getSpeed(vehicle_id)

                acceleration = traci.vehicle.getAcceleration(vehicle_id)

                heading = traci.vehicle.getAngle(vehicle_id)

                writer.writerow({
                    "timestamp": timestamp,
                    "vehicle_id": vehicle_id,
                    "x": position[0],
                    "y": position[1],
                    "speed": speed,
                    "acceleration": acceleration,
                    "heading": heading
                })

                total_records += 1

finally:
    traci.close()

print("\nSUMO mobility extraction completed!")
print("Total records:", total_records)
print("Output file:", OUTPUT_FILE)
