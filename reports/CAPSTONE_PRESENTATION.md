# Flood Predictor — ML-Based Flood Prediction for Ungauged Rivers
## Capstone Project Presentation

---

### Slide 1: Problem & Motivation
- **Challenge:** Gauged river monitoring covers only a fraction of Indian catchments; ungauged basins lack local historical discharge series needed to calibrate physics models or set empirical flood thresholds (Q98/Q95).
- **Goal:** Build an end-to-end ungauged flood-forecasting stack that predicts continuous streamflow uncertainty (`Q10 / Q50 / Q90` in m³/s) and issues **strictly causal** flood warnings (`YES / NO / UNKNOWN`, `NORMAL / ALERT / HIGH_RISK / UNKNOWN`).
- **Key Constraint:** Zero target streamflow or same-day observed weather leakage at forecast issuance time.

---

### Slide 2: Dataset & Strict Spatial Split Design
- **CAMELS-IND (472 catchments, 1980–2020):**
  - `169` Train | `36` Validation | `37` Held-Out Unseen Test (19 Mahanadi, 18 Narmada) | `5` Operational Ungauged Demo (`05020, 15029, 17004, 17010, 17020`).
  - Zero overlap across any split (`0` shared basins, `0` cross-partition river graph edges).
- **INDOFLOODS Ground-Truth Flood Events:**
  - `67` eligible train (`13` matched across 5 independent hydrological OOF folds, `732,576` daily rows, `0.94%` prevalence).
  - `15` eligible validation (`13` matched in Cauvery + Tapi, `152,305` rows, `2.60%` prevalence).
  - `3` eligible held-out test (`12004, 12020, 12026` in Narmada, **zero** Narmada gauges in train/val).

---

### Slide 3: Coupled Spatiotemporal Architecture
- **Stage 1 — Continuous Discharge Uncertainty (`Option B`):**
  - **Temporal Encoder (`RegionalTCN`):** 64-day causal dilated convolutions (20 dynamic features) + 129 static catchment attributes -> `[B, 128]`.
  - **Spatial Encoder (`RiverGAT`):** Directed HydroRIVERS graph message passing (6 node, 4 edge features) -> `[N, 64]`.
  - **Quantile Head:** Pinball-loss residual head predicting strictly non-crossing `[Q10, Q50, Q90]` (m³/s).
- **Stage 2 — Operational Flood Classifier (`Track B2 Strict t-1`):**
  - 47 strictly causal features (`forcing_lag_days=1`): Option B quantiles + 30-day Q50 dynamics + RegionalQ98 proxy + `t-1` shifted weather/soil + 15 physiographic traits -> `XGBoost` + Two-Tier Screening.

---

### Slide 4: Discharge Results (Strict Period Match: 1999–2009)
Live verification across **all 37 unseen test catchments** (`135,161` daily steps; max diff vs archived CSV = `0.0029 m³/s`, `0` crossings):

| Model (1999-10-01 to 2009-09-30) | Median NSE | Mean NSE | Median KGE | Median r | NSE > 0 (%) | 80% PICP / MPIW |
|---|---:|---:|---:|---:|---:|---|
| **Option B (TCN + GAT + Quantiles)** | **0.2344** | **-0.2914** | **0.2794** | **0.7019** | **81.08%** (30/37) | **90.50% / 185.1 m³/s** |
| **RegionalTCN (Live Ablation)** | 0.1936 | -2.1544 | 0.1981 | 0.6854 | 64.86% (24/37) | — |
| **XGBoost Regression Baseline** | -3.0106 | -45.4230 | -5.4082 | 0.5929 | 24.32% (9/37) | — |

- Adding `RiverGAT + QuantileHead` boosts median NSE by `+0.0408`, shrinks worst-case outlier error (`Mean NSE: -2.15 -> -0.29`), and provides well-covered uncertainty intervals.

---

### Slide 5: Flood Classification Tracks & Same-Day Weather Discovery
- **Audit Discovery:** Original `Track B1` (`models/flood_classifier/`) used observed day-$t$ meteorology (`prcp(mm/day)`, etc.). Since day-$t$ weather is unavailable before flood day $t$, we preserved B1 untouched as a **non-operational upper-bound benchmark** and built **Track B2 Strict $t-1$** (`models/flood_classifier_strict_t1/`).
- **Track A (Q98/Q95 Thresholds, Narmada 1999–2009):** `Q98` catches `7/11` events (`PR-AUC 0.396`); requires historical flow unavailable in ungauged basins.
- **Track B2 Strict $t-1$ XGBoost (Held-out Narmada):**
  - `1980–2020` (135 flood days, 67 events): `ROC-AUC = 0.9866 (raw) / 0.9841 (Val-Iso)`, `PR-AUC = 0.2798 (raw)`.
  - `1999–2009` (15 flood days, 11 events): `ROC-AUC = 0.9858 (raw) / 0.9847 (Val-Iso)`, `PR-AUC = 0.1508 (raw)`.

---

### Slide 6: Calibration Shift & Two-Tier Screening Design
- **Why Probability Calibration Shifts:** Validation prevalence (`2.60%`) is **8.1x higher** than `1980–2020` Narmada test prevalence (`0.32%`). Unshifted `Val-Isotonic` yields `Brier = 0.0498`, `ECE = 0.0975`, whereas `Train-OOF-Platt` (0.94% base rate) achieves `Brier = 0.00319`, `ECE = 0.0084`, `LogLoss = 0.0212`.
- **Two-Tier Screening Thresholds (Validation-Selected, NOT Official CWC Levels):**
  - **`ALERT >= 0.21`** (`Val FAR <= 1%`): **98.5% recall** (`133/135`), **97.0% events** (`65/67` in 1980–2020; **`11/11`** in 1999–2009), `FAR = 14.67%`.
  - **`HIGH_RISK >= 0.69`** (`Val FAR <= 0.1%`): **93.3% recall** (`126/135`), **91.0% events** (`61/67`), **4.1x fewer false alarms** (`14.09` alerts/catchment-yr, `FAR = 3.57%`).

---

### Slide 7: Per-Catchment Test Breakdown (Narmada, 1980–2020, Strict t-1 XGBoost)
| Station | Events (`±1d` @ 0.21 / 0.69) | ROC-AUC | PR-AUC | Recall (`0.21`) | Alerts/yr (`0.69`) |
|---|---|---:|---:|---:|---:|
| **12004 Barmanghat** (30d, 18 ev) | **18/18** / **18/18** | 0.9928 | 0.1671 | 100.0% | 17.4 |
| **12020 Garudeshwar** (20d, 12 ev) | **12/12** / **11/12** | 0.9925 | 0.0938 | 100.0% | 4.4 |
| **12026 Hoshangabad** (85d, 37 ev) | **35/37** / **32/37** | 0.9769 | 0.2411 | 94.6% | 20.5 |

---

### Slide 8: Live Operational CLI & Demo Output
Command: `python -m src.predict --catchment_id <ID> --date <YYYY-MM-DD>`
- **`12026` @ `2005-08-18` (TEST):** `Q10/Q50/Q90 = 123.6 / 1219.1 / 4511.3 m³/s` | Risk `0.4921` | `Flood: YES` | `Tier: ALERT`
- **`12004` @ `2006-08-05` (TEST):** `Q10/Q50/Q90 = 73.7 / 315.9 / 849.5 m³/s` | Risk `0.2971` | `Flood: YES` | `Tier: ALERT`
- **`05020, 15029, 17004, 17010, 17020` (5 UNGAUGED DEMO):** All run cleanly (`Q50 = 2.6–37.6 m³/s`, `NORMAL`); no fake ground-truth accuracy claimed.
- **`12026` @ `1980-01-05` (<64d history):** Explicitly returns `UNKNOWN / INSUFFICIENT DATA`, `Flood: UNKNOWN`, `Tier: UNKNOWN`.

---

### Slide 9: Engineering & Test Verification
- **84 / 84 automated tests passing (`0` failed, `0` skipped)** across 12 test suites (`tests/test_end_to_end_predict.py` + 11 existing suites).
- Bit-for-bit invariance test verifies corrupting day-$t$ forcing to `+99999.0` or removing day-$t$ records produces **zero prediction change**.
- Audit verified `0` data/target leakage across splits, OOF folds, static attributes, and river graphs.

---

### Slide 10: Key Limitations & Next Steps
- **Limitations:** Flood labels match only 3 Narmada test gauges (`15` flood days in `1999–2009`); free historical 1980–2020 Indian NWP reforecasts are unavailable locally; screening categories are experimental ML thresholds (not official CWC warning stages).
- **Future Work:** Couple real-time 24h IMD/GEFS NWP forecasts calibrated on forecast errors, add multi-basin flood event archives (Mahanadi/Godavari/Krishna), and deploy batch monitoring.
