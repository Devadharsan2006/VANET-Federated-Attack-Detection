# Real-Time SUMO Attack Detection Guide

This guide explains how to run the integrated **real-time SUMO + TraCI V2V attack detection simulation** with live visual color-coding in `sumo-gui` and interactive replay in the **Streamlit dashboard**.

## 1. Prerequisites

- SUMO 1.29.0 installed (`sumo.exe` and `sumo-gui.exe` on `PATH` — verified in `C:\Program Files\SUMO\bin\`).
- Python 3.10+ with `torch`, `scikit-learn`, `xgboost`, `pandas`, `numpy`, `scipy`, `joblib`, `traci`, `sumolib`, `streamlit`, `plotly`, `matplotlib`.
- Reconstructed scaler & trained FL checkpoints:
  - `federated_learning/results/global_scaler.joblib` (already reconstructed from `global_split.npz` with max diff `1.78e-15`)
  - `evaluation/results/models/adaptive_fl.pt`
  - `evaluation/results/models/robust_fl.pt`
  - `evaluation/results/models/fedavg_fl.pt`

If you ever need to regenerate all FL experiments and checkpoints:

```powershell
python evaluation/run_experiments.py
```

## 2. Run Real-Time Visual Simulation (`sumo-gui`)

Open a PowerShell terminal in the repository root (`D:\fyp\VANET-Federated-Attack-Detection`) and run:

```powershell
python sumo_simulation/realtime_attack_detection.py --mode sumo-gui --scenario medium --model adaptive_fl --delay 0.15
```

### What you will see in `sumo-gui`

As the simulation runs (120 seconds, 1-second steps, attacks start at `t = 15s`), every vehicle's Basic Safety Message (BSM) kinematics are converted into the exact 11 `SELECTED_FEATURES`, classified live by the Federated Learning global model, and color-coded directly inside `sumo-gui`:

| Vehicle Color | Status | Meaning |
|---|---|---|
| **Green** | `TN_Normal` | Normal vehicle message correctly classified |
| **Red** | `TP_Detected_Attack` | Spoofed/malicious message **detected** — alert raised! |
| **Orange** | `FN_Missed_Attack` | Malicious message missed by detector |
| **Yellow** | `FP_False_Alarm` | Normal vehicle falsely flagged as suspicious |

Click any vehicle in `sumo-gui` → *Show Parameter* to inspect its live `fl_status` and `fl_attack_prob` values!

### Useful CLI options

```powershell
# Low traffic (20 vehicles), slower step for presentation demo
python sumo_simulation/realtime_attack_detection.py --mode sumo-gui --scenario low --model adaptive_fl --delay 0.25

# High traffic (80 vehicles), compare Centralized XGBoost
python sumo_simulation/realtime_attack_detection.py --mode sumo-gui --scenario high --model xgb --delay 0.10

# Test raw SUMO coordinates (triggers live PSI concept drift alerts!)
python sumo_simulation/realtime_attack_detection.py --mode sumo --scenario medium --coord-mode raw

# Headless fast run (generates telemetry + summary for Streamlit dashboard)
python sumo_simulation/realtime_attack_detection.py --mode sumo --scenario medium --model adaptive_fl --attack-ratio 0.25

# Adjust detection threshold to boost Attack Recall (e.g. 0.35 instead of 0.50)
python sumo_simulation/realtime_attack_detection.py --mode sumo-gui --scenario medium --model adaptive_fl --threshold 0.35 --delay 0.15
```

## 3. Injected Attack Types

After `t = 15s`, designated attacker vehicles (default `25%`) broadcast falsified BSM claims mimicking VeReMi attacks:

1. `constant_pos_offset` — shifts claimed position by `(+180m, -150m)`.
2. `random_pos_jump` — adds random position offset in `[-450m, +450m]`.
3. `speed_spoofing` — claims unrealistic high speed (`>= 32 m/s`, `3×` actual).
4. `sudden_stop_ghost` — claims `0 m/s` and `-4.5 m/s²` braking while moving.
5. `accel_spoofing` — claims extreme `±4.5 m/s²` acceleration spikes.

## 4. Launch the Streamlit Dashboard

After running experiments and the SUMO simulator, start the interactive dashboard:

```powershell
streamlit run dashboard/app.py
```

Open the URL printed in your terminal (typically `http://localhost:8501`). Use the **Refresh Data** button in the sidebar after running a new `sumo-gui` simulation to immediately load the updated telemetry, attack distributions, replay map, and suspicious vehicle alerts!
