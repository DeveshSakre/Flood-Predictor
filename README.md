# Flood Predictor — ML-Based Flood Prediction for Ungauged Rivers

**End-to-End Discharge Uncertainty & Strict Causal ($t-1$) Flood Risk Classification**

**Repository:** `Flood-Predictor-member4`  
**Status:** Complete, Integrated & Verified (`84/84` automated tests passing)  
**Primary Inference CLI:** `python -m src.predict --catchment_id <5-digit ID> --date <YYYY-MM-DD>`

---

## Project Overview

This capstone builds an out-of-sample hydrological forecasting and flood-risk warning stack for ungauged Indian river catchments using **CAMELS-IND** (472 catchments, 1980–2020), **HydroRIVERS / HydroBASINS** directed river topology, and **INDOFLOODS** verified flood-event records.

The operational pipeline joins two frozen stages under strict partition and causal isolation:
1. **Option B Discharge Uncertainty Model (`RegionalTCN + RiverGAT + QuantileHead`):** Predicts continuous daily streamflow quantiles `[Q10, Q50, Q90]` in m³/s with `0.0%` quantile crossing using `t-64..t-1` weather memory, `129` static physiographic traits, and directed graph message passing.
2. **Track B2 Strict $t-1$ Causal Flood Classifier (`XGBoost`):** Uses `47` strictly causal inputs (Option B quantiles, 30-day Q50 dynamics, train-fitted `RegionalQ98Estimator`, strictly lagged `t-1` meteorology/soil, and approved physiography — zero day-$t$ observed weather!) to output flood risk scores, `YES/NO/UNKNOWN` decisions, and experimental screening tiers (`NORMAL / ALERT / HIGH_RISK / UNKNOWN`).

> **Important Scientific Disclaimers:**
> - Experimental screening categories (`NORMAL / ALERT / HIGH_RISK / UNKNOWN`) use validation-selected thresholds (`ALERT >= 0.21`, `HIGH_RISK >= 0.69`) and are **not** official Central Water Commission (CWC) warning stages.
> - INDOFLOODS ground-truth flood labels match **3 Narmada held-out test gauges** (`12004, 12020, 12026`); the **5 operational demo catchments** (`05020, 15029, 17004, 17010, 17020`) run as forward prediction demonstrations with no ground-truth labels.
> - Because validation flood prevalence (`2.60%`) exceeds Narmada test prevalence (`0.32%`), validation-isotonic outputs serve as screening rank scores (`Train-OOF-Platt` provides base-rate-consistent probabilities on `0.94%` training prevalence).

---

## Verified Experimental Results

### 1. Continuous Discharge Evaluation (`37` Unseen Test Catchments)
Verified live in [`experiments/baseline/verify_discharge_pipeline.py`](experiments/baseline/verify_discharge_pipeline.py) and saved to [`results/comparison/verified_discharge_comparison.csv`](results/comparison/verified_discharge_comparison.csv):

| Model | Evaluation Period | Median NSE | Mean NSE | Median KGE | Median r | NSE > 0 (%) | 80% PICP / MPIW |
|---|---|---:|---:|---:|---:|---:|---|
| **Option B (TCN + GAT + Quantiles)** | `1999-10-01` to `2009-09-30` (Matched) | **0.2344** | **-0.2914** | **0.2794** | **0.7019** | **81.08%** (30/37) | **90.50% / 185.09 m³/s** |
| **RegionalTCN (Live Checkpoint)** | `1999-10-01` to `2009-09-30` (Matched) | 0.1936 | -2.1544 | 0.1981 | 0.6854 | 64.86% (24/37) | — |
| **XGBoost Baseline** | `1999-10-01` to `2009-09-30` (Matched) | -3.0106 | -45.4230 | -5.4082 | 0.5929 | 24.32% (9/37) | — |
| **RegionalTCN (Committed)** | `1980–2020` Full Record | 0.2072 | -1.9023 | 0.2253 | 0.6844 | 70.27% (26/37) | — |
| **Base TCN (Committed)** | `1980–2020` Full Record | 0.1498 | -0.0612 | -0.0815 | 0.6315 | 83.78% (31/37) | — |
| **XGBoost Baseline** | `1980–2020` Full Record | -3.2423 | -29.9061 | -5.6373 | 0.6137 | 24.32% (9/37) | — |

### 2. Flood Classification Evaluation (3 Held-Out Narmada Test Gauges)
Three tracks are preserved independently:
- **Track A (Pre-1999 Statistical Q98/Q95 Proxies):** [`results/flood_risk/risk_evaluation_summary.json`](results/flood_risk/risk_evaluation_summary.json) — Q98 achieves `7/11` events (`PR-AUC 0.3956`) in `1999–2009`, but requires historical flow observations.
- **Track B1 (Same-Day-Weather Research Benchmark — Non-Operational):** [`results/flood_classifier/evaluation_summary.json`](results/flood_classifier/evaluation_summary.json) — XGBoost achieves `1980–2020` `ROC-AUC = 0.9865`, `PR-AUC = 0.3397`, `65/67` events (`98.5%` day recall).
- **Track B2 (Strict $t-1$ Causal Operational XGBoost):** [`results/flood_classifier_strict_t1/strict_t1_summary.json`](results/flood_classifier_strict_t1/strict_t1_summary.json) — Zero day-$t$ observed weather:
  - **Discrimination (`1980–2020`, 67 events / 135 flood days):** `ROC-AUC = 0.9866 (raw) / 0.9841 (Val-Iso)`, `PR-AUC = 0.2798 (raw)`.
  - **Discrimination (`1999–2009`, 11 events / 15 flood days):** `ROC-AUC = 0.9858 (raw) / 0.9847 (Val-Iso)`, `PR-AUC = 0.1508 (raw)`.
  - **Two-Tier Screening (`1980–2020`):** `ALERT >= 0.21` detects **`65/67` events (97.0%)** and **`133/135` days (98.5%)** (`FAR = 14.67%`); `HIGH_RISK >= 0.69` detects **`61/67` events (91.0%)** with `FAR = 3.57%` (`14.09` alerts/catchment-year).

---

## Environment Setup

```powershell
# Activate project virtual environment (Python 3.13)
.\.venv\Scripts\Activate.ps1
```

Raw dataset paths default to `data/raw` (`CAMELS_IND_All_Catchments` and `INDOFLOODS_dataset`) and can be overridden via environment variable `FLOOD_RAW_DIR` or `--raw_dir`.

---

## Reproducible Commands

### 1. End-to-End Operational Prediction CLI (`Strict t-1`)
```powershell
# Held-out unseen Narmada test catchment
.\.venv\Scripts\python.exe -m src.predict --catchment_id 12026 --date 2005-08-18

# Operational ungauged demo catchment (JSON output)
.\.venv\Scripts\python.exe -m src.predict --catchment_id 05020 --date 2005-08-18 --json

# Insufficient <64d lookback history edge case (returns UNKNOWN)
.\.venv\Scripts\python.exe -m src.predict --catchment_id 12026 --date 1980-01-05
```

### 2. Capstone Live Demo & Audits
```powershell
# End-to-end live demo across Narmada test & all 5 ungauged demo basins
.\.venv\Scripts\python.exe -m experiments.demo.capstone_demo

# Period-matched discharge verification across all 37 test catchments
.\.venv\Scripts\python.exe experiments\baseline\verify_discharge_pipeline.py

# Full split, OOF fold, graph isolation, INDOFLOODS, & strict t-1 leakage audit
.\.venv\Scripts\python.exe experiments\audit\run_full_leakage_and_data_audit.py
```

### 3. Training & Experiment Reproduction
```powershell
# Stage 4 OOF Option B forecast generation
.\.venv\Scripts\python.exe experiments\flood_classifier\prepare_training_data.py

# Strict t-1 operational flood classifier training, calibration & two-tier evaluation
.\.venv\Scripts\python.exe experiments\flood_classifier_strict_t1\run_strict_t1_experiment.py

# Original same-day benchmark training & verification
.\.venv\Scripts\python.exe experiments\flood_classifier\train_classifier.py
.\.venv\Scripts\python.exe experiments\flood_classifier\evaluate_classifier.py
```

### 4. Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```
Latest full-suite verification log: [`results/logs/pytest_full_suite.log`](results/logs/pytest_full_suite.log) (**84 passed, 0 failed, 0 skipped**).

---

## Key Repository Artifacts

| Path | Purpose |
|---|---|
| [`src/predict.py`](src/predict.py) | Unified operational `strict_t1` inference engine & CLI (`python -m src.predict`) |
| [`src/models/regional_tcn.py`](src/models/regional_tcn.py) | `RegionalTCN` temporal-static discharge encoder |
| [`src/models/river_gat.py`](src/models/river_gat.py) | `RiverGAT` directed river-network spatial encoder |
| [`src/uncertainty/quantile_regression.py`](src/uncertainty/quantile_regression.py) | `QuantileHead` non-crossing `[P10, P50, P90]` module |
| [`src/flood_classifier/feature_builder.py`](src/flood_classifier/feature_builder.py) | Causal feature pipeline supporting `forcing_lag_days=1` (`strict_t1`) |
| [`src/flood_classifier/calibration.py`](src/flood_classifier/calibration.py) | Platt/isotonic calibration, prior-shift adjustment, two-tier evaluation |
| [`reports/CAPSTONE_AUDIT_REPORT.md`](reports/CAPSTONE_AUDIT_REPORT.md) | Phase 1 repository & checkpoint audit |
| [`reports/CAPSTONE_FINAL_REPORT.md`](reports/CAPSTONE_FINAL_REPORT.md) | Comprehensive final technical Capstone report |
| [`reports/CAPSTONE_PRESENTATION.md`](reports/CAPSTONE_PRESENTATION.md) | Defense slide deck summary |
| [`reports/strict_t1_vs_benchmark_report.md`](reports/strict_t1_vs_benchmark_report.md) | Strict $t-1$ causality, NWP & distribution-shift calibration study |
