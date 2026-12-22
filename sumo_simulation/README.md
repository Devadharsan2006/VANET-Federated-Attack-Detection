
# SUMO Simulation and Mobility Management

## 1. Overview

This module implements the SUMO-based vehicular mobility simulation for the VANET Federated Attack Detection project.

It generates vehicle mobility information and proximity-based Vehicle-to-Vehicle (V2V) communication records under three different traffic conditions: low, medium and high.

The simulation uses SUMO 1.29.0 and Python TraCI to retrieve vehicle information at every simulation timestep.

## 2. Simulation Environment

- Simulator: SUMO 1.29.0
- Programming language: Python
- SUMO interface: TraCI
- Simulation duration: 120 seconds
- Simulation step length: 1 second
- Road network: 3 x 3 grid
- Grid block length: 200 metres
- Number of directed road edges: 24
- Number of lanes per edge: 2
- Vehicle type: Passenger car
- Maximum vehicle speed: 13.89 m/s
- Vehicle acceleration: 2.6 m/s²
- Vehicle deceleration: 4.5 m/s²
- V2V communication range: 100 metres (assumed simulation parameter)

## 3. Traffic Scenarios

Three traffic scenarios are generated using the same road network and vehicle configuration.

| Scenario | Vehicles per route | Total vehicles |
|---|---:|---:|
| Low | 5 | 20 |
| Medium | 10 | 40 |
| High | 20 | 80 |

There are four vehicle routes in the simulation.

## 4. Mobility Data Generation

Vehicle mobility information is extracted using Python TraCI.

The following information is recorded for each active vehicle at every simulation timestep:

- timestamp: Simulation time in seconds.
- vehicle_id: Unique SUMO vehicle identifier.
- x: Vehicle X-coordinate in metres.
- y: Vehicle Y-coordinate in metres.
- speed: Vehicle speed in metres per second.
- acceleration: Vehicle acceleration in metres per second squared.
- heading: Vehicle direction in degrees according to SUMO's angle convention.

## 5. V2V Message Generation

V2V communication records are generated from the extracted mobility data.

For every simulation timestep, the Euclidean distance between vehicle pairs is calculated.

The distance formula is:

d = sqrt((x1 - x2)^2 + (y1 - y2)^2)

If two vehicles are within the configured 100-metre communication range, two directed communication records are generated:

- Vehicle A to Vehicle B.
- Vehicle B to Vehicle A.

The V2V CSV contains:

- timestamp
- sender_id
- receiver_id
- distance_m
- sender_x
- sender_y
- sender_speed
- sender_acceleration
- sender_heading

These are simulated proximity-based communication records derived from SUMO mobility states. They are not actual wireless packet transmissions.

## 6. Generated Dataset Files

### Low traffic

- low_traffic_mobility.csv
- low_traffic_v2v.csv

### Medium traffic

- medium_traffic_mobility.csv
- medium_traffic_v2v.csv

### High traffic

- high_traffic_mobility.csv
- high_traffic_v2v.csv

## 7. Dataset Generation Results

| Scenario | Vehicles | Mobility records | V2V messages |
|---|---:|---:|---:|
| Low | 20 | 1,270 | 1,880 |
| Medium | 40 | 2,586 | 14,516 |
| High | 80 | 5,306 | 87,710 |

All configured vehicles were observed in their respective simulations.

## 8. Validation Results

All three scenarios passed the implemented validation checks.

- Expected vehicle counts were verified.
- No missing values were found in the generated datasets.
- No duplicate vehicle-timestamp records were found in mobility data.
- No self-messages were found in V2V data.
- All generated V2V distances were within the configured 100-metre range.
- All expected vehicles appeared as V2V senders and receivers.

## 9. Execution Instructions

Run the following commands from the repository root directory.

### Generate the original mobility dataset

```cmd
python sumo_simulation\extract_mobility.py
```

### Generate the original V2V dataset

```cmd
python sumo_simulation\generate_v2v.py
```

### Generate all traffic scenarios

```cmd
python sumo_simulation\run_traffic_scenarios.py
```

### Validate all traffic scenarios

```cmd
python sumo_simulation\validate_scenarios.py
```

## 10. Project Integration

The generated mobility datasets can be used for vehicle mobility analysis and integration with other VANET modules.

The V2V datasets provide proximity-based sender-receiver information for communication and connectivity analysis.

These datasets represent clean simulated mobility and communication records. Malicious behaviour, attack injection, attack labels and federated-learning client mapping are handled separately as part of the other project modules.

## 11. Important Assumptions

- The communication range of 100 metres is a configurable simulation assumption.
- V2V records are generated using vehicle positions at the same simulation timestamp.
- A pair of vehicles within range generates two directed communication records.
- Vehicle IDs represent SUMO vehicles and are not automatically federated-learning client IDs.
- The generated data does not contain attack labels or malicious message modifications.
