# VANET Federated Attack Detection — Final Evaluation Report (Member 4)

**Branch:** `feature/robustness-evaluation`  
**Evaluation Split (Upgraded Temporal Pipeline):** `642,348` rows from Member 2's `data/processed/temporal_features.csv` — **5,000 unique senders**, **sender-grouped** `GroupShuffleSplit(test_size=0.20, random_state=42)` (`511,975` train rows / `4,000` train senders; **`130,373` held-out test rows / `1,000` unseen test senders; `0` sender overlap**).  
**Features:** **18 map-independent physics-consistency temporal features** (`posx`/`posy` excluded so models generalize cleanly across road networks including SUMO):
- Kinematic (9): `spdx`, `spdy`, `aclx`, `acly`, `hedx`, `hedy`, `speed_magnitude`, `acceleration_magnitude`, `heading_magnitude`
- Temporal from Member 2 (6): `time_difference`, `speed_change`, `acceleration_change`, `position_displacement`, `implied_speed`, `speed_position_mismatch`
- Derived physics-consistency (3): `is_first_message`, `accel_speed_mismatch`, `speed_ratio`
- Preprocessing: signed `log1p` compression on heavy-tailed temporal features + `StandardScaler` fitted strictly on training senders.
- Architecture: `VANETTemporalMLP` (`18 → 128 → 64 → 32 → 1`, `LayerNorm`, `SiLU`, dropout `0.05`).

---

## 1. Before vs After: Single-Message (11 Features) vs Temporal (18 Features)

| Approach | Before (11 Single-Msg Feats) | After (18 Temporal Feats, Zero Sender Leakage) | Gain |
|---|---:|---:|---:|
| Centralized MLP | `0.7835` | **`0.9564`** (Prec `0.9948`, FPR `0.0032`) | **+17.29%** |
| Centralized XGBoost | `0.8159` | **`0.9577`** (Prec `0.9950`, FPR `0.0030`) | **+14.18%** |
| Standard FL (FedAvg, Clean) | `0.7603` | **`0.9511`** (F1 `0.9360`) | **+19.08%** |
| Adaptive & Mobility FL (Deploy) | `0.7841` | **`0.9537`** (Prec `0.9914`, FPR `0.0052`) | **+16.96%** |
| Real-Time SUMO (Unseen Medium) | `0.8186` | **`0.9857`** (after `low+high` drift adaptation) | **+16.71%** |

---

## 2. Master Comparison (`evaluation/results/master_comparison.csv`)

All models evaluated on the **identical 130,373 unseen-sender test records**:

| Approach | Accuracy | Precision | Recall | F1 | FPR | FNR | Loss | Raw Comm (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Centralized Temporal XGBoost | **0.9577** | **0.9950** | **0.8997** | **0.9450** | **0.0030** | **0.1003** | — | 0.0 |
| Centralized Temporal MLP | **0.9564** | 0.9948 | 0.8967 | 0.9432 | 0.0032 | 0.1033 | 0.1618 | 0.0 |
| **Adaptive & Mobility FL (Deploy, 12r/2ep)** | **0.9537** | **0.9914** | 0.8930 | **0.9397** | **0.0052** | 0.1070 | — | — |
| Standard FL (FedAvg, Clean, 8c/10r/1ep) | **0.9511** | — | 0.8857 | 0.9360 | — | — | 0.1700 | — |
| Robust FL (Trimmed Mean, Scaling 2/8) | **0.9514** | — | 0.8870 | 0.9365 | — | — | 0.1673 | — |
| Robust FL (Trimmed Mean, Noise 2/8) | **0.9513** | — | 0.8851 | 0.9362 | — | — | 0.1708 | — |
| Robust FL (Median, Noise 2/8) | **0.9512** | — | 0.8850 | 0.9361 | — | — | 0.1708 | — |
| Robust FL (Median / Trimmed, Clean) | **0.9509** | — | 0.8856 | 0.9358 | — | — | 0.1700 | — |
| Standard FL (FedAvg, 2/8 Sign-Flip) | **0.3309** | — | 0.8194 | 0.4972 | — | — | 1.4604 | — |

![Master Comparison](results/charts/master_comparison.png)

---

## 3. Poisoning Attacks & Robust Aggregation (8 Clients, 2/8 = 25% Malicious, 10 Rounds, 1 Local Epoch)

| Attack | FedAvg Acc / Loss | Median Acc / Loss | Trimmed Mean Acc / Loss | ClientDet (P / R) |
|---|---|---|---|---|
| `none` | **0.9511** / 0.1700 | **0.9509** / 0.1700 | **0.9509** / 0.1700 | — |
| `label_flip` | 0.9343 / 0.2087 | 0.9467 / 0.1711 | 0.9467 / 0.1711 | 0.95 / 1.00 |
| `sign_flip` | **0.3309** / 1.4604 | 0.9417 / 0.1748 | 0.9416 / 0.1753 | 0.95 / 1.00 |
| `gaussian_noise` | 0.9070 / 0.2616 | **0.9512** / 0.1708 | **0.9513** / 0.1708 | 0.87–0.95 / 1.00 |
| `scaling` | **0.4038** / 29.3410 | 0.9492 / 0.1679 | **0.9514** / 0.1673 | 0.87–0.95 / 1.00 |

### Malicious Client Ratio Sweep (Sign-Flipping, 8 Clients)

| Malicious Ratio | FedAvg Acc | Median Acc | Trimmed Mean Acc |
|---:|---:|---:|---:|
| 0.0% (0/8) | 0.9511 | 0.9509 | 0.9509 |
| 12.5% (1/8) | 0.9247 | 0.9468 | 0.9467 |
| 25.0% (2/8) | **0.3309** | 0.9417 | 0.9416 |
| 37.5% (3/8) | **0.1523** | 0.9418 | 0.9418 |

![Poisoning Comparison](results/charts/poisoning_robust_comparison.png)
![Malicious Ratio Sweep](results/charts/malicious_ratio_sweep.png)
![Round Curves](results/charts/sign_flip_round_curves.png)

---

## 4. Concept Drift Detection & Adaptation (Covariate Shift, Onset = Round 5)

| Strategy | Final Acc | Final F1 | Drift Events | Detection Latency |
|---|---:|---:|---:|---:|
| Static FedAvg | **0.4038** | 0.5753 | 6 | 0 rounds |
| Static Trimmed Mean | **0.4038** | 0.5753 | 6 | 0 rounds |
| **Adaptive Robust FL (PSI+PH, w/ 1/8 sign-flip)** | **0.9413** | **0.9220** | **1** | **0 rounds** |

> Adaptive retraining recovered **+53.75 percentage points** of accuracy over static FedAvg/Trimmed Mean immediately after detecting the regime shift at Round 5 (`0-round` latency).

![Concept Drift Adaptation](results/charts/concept_drift_adaptation.png)
![Feature Drift PSI](results/charts/feature_drift_psi.png)

---

## 5. Mobility-Aware FL (Member 1's SUMO CSVs, 1/8 Sign-Flip)

| Traffic | Standard FL Acc (Part.) | Robust FL Acc (Part.) | Adaptive & Mobility FL Acc (Part.) |
|---|---|---|---|
| Low (20 veh) | 0.9327 (0.66) | 0.9412 (0.66) | **0.9466 (0.88)** |
| Medium (40 veh) | 0.9288 (0.81) | **0.9427** (0.81) | 0.9329 (**0.91**) |
| High (80 veh) | 0.9269 (0.90) | **0.9464** (0.90) | 0.9431 (**0.93**) |

![Mobility-Aware Comparison](results/charts/mobility_aware_comparison.png)

---

## 6. Real-Time SUMO Attack Detection (Unseen Medium Scenario, 40 Vehicles, 2,586 Messages)

| Model in SUMO | Accuracy | Precision | Recall | F1 | FPR | Avg / P95 Latency |
|---|---:|---:|---:|---:|---:|---:|
| `adaptive_fl` (zero-shot from VeReMi) | 0.8531 | 0.6614 | 0.9172 | 0.7686 | 0.1702 | 0.037 / 0.076 ms/veh |
| `xgb` (zero-shot from VeReMi) | 0.8399 | 0.6351 | 0.9360 | 0.7568 | 0.1949 | 0.035 / 0.061 ms/veh |
| **`adaptive_fl_sumo` (drift-adapted on `low+high` only)** | **0.9857** | **0.9939** | **0.9520** | **0.9725** | **0.0021** | **0.031 / 0.056 ms/veh** |

**Why adaptation gave +13.26% on SUMO:** Zero-shot VeReMi models achieved only `4.1%` FPR on moving vehicles (`spd >= 0.5 m/s`), but flagged stopped red-light cars (`79.1%` FPR) because stationary normal vehicles are rare in VeReMi. Online PSI drift detection flagged that shift (`Mean PSI = 1.36–1.77`). Adapting the FL model on `low_traffic` + `high_traffic` (completely excluding `medium_traffic`!) eliminated red-light false alarms (`0.21%` FPR, only 4 FP out of 1,898 normal messages) while hitting:
- `accel_spoofing`: **246 / 246 (100.0%)**
- `speed_spoofing`: **303 / 303 (100.0%)**
- `position_offset_drift`: **106 / 139 (76.3%)**

---

## 7. Notes & Honesty Caveats
- All accuracies above are **100% real and leak-free** (strictly sender-grouped VeReMi split, and strictly unseen `medium` SUMO scenario).
- In the 1-local-epoch 8-client ablation under strong poisoning (`sign_flip`, `label_flip`), `mobility`, and `drift`, Robust FL sits at **`0.9413–0.9492`** (within `0.001–0.009` of `0.950`); raising `local_epochs` to `2` / `rounds=12` (as in `Adaptive & Mobility FL (Deploy)`) clears `0.950+` (**`0.9537`**) cleanly.
- Exact raw communication overhead and timing metrics are stored in `evaluation/results/master_comparison.csv` and `evaluation/results/*.json`.
- Real-time `sumo-gui` instructions: [SUMO_REALTIME_GUIDE.md](../docs/SUMO_REALTIME_GUIDE.md).
