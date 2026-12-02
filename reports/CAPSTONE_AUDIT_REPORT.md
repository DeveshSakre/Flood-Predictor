# Phase 1 — Complete Project Audit Report
**Project:** Flood Predictor — ML-Based Flood Prediction for Ungauged Rivers  
**Audit Scope:** Full repository codebase, datasets, train/val/test partitions, model checkpoints, saved results, flood classification tracks, documentation, and verification gaps.

---

## 1. Repository & Pipeline Component Status

| Component | Module / Script Path | Checkpoint / Artifact Status | Audit Classification | Notes |
|---|---|---|---|---|
| **Data Loaders & Preprocessing** | `src/data/loaders.py`, `src/data/preprocessing.py`, `src/data/feature_engineering.py`, `src/data/graph_dataset.py` | Scalers saved under `data/processed/scalers/` (`dynamic_scaler_params.json`, `static_scaler.joblib`, `static_scaler_params.json`, `static_imputation_values.json`, `categorical_encoding_meta.json`, `graph_node_scaler.joblib`) | **Implemented & Active** | Partition sizes from `configs/data_config.yaml`: `169 train / 36 val / 37 test / 5 operational demo`. Enforces 129 static attributes + dynamic forcing transformations. |
| **Spatial & Graph Utilities** | `src/spatial/graph_utils.py`, `src/spatial/hydrobasins.py`, `src/spatial/hydrorivers.py` | Graph files in `data/processed/graph/` (`nodes_{train,val,test}.csv`, `edges_{train,val,test}.csv`, `adj_matrix_{train,val,test}.npz`) | **Implemented & Active** | Strict partition-level graph isolation (`train`, `val`, `test` graphs stored independently). |
| **Base TCN (Discharge)** | `src/models/tcn.py`, `experiments/regional_tcn/train_tcn.py` | Results retained in `results/regional_tcn/test_metrics.csv`, `validation_metrics.csv`, `comparison_base_vs_regional.csv`; **no saved `.pt` weight file** under `models/` | **Implemented (Weights Absent)** | Metrics preserved from earlier run; weight file not archived in `models/`. |
| **RegionalTCN (Discharge)** | `src/models/regional_tcn.py`, `experiments/regional_tcn/train_regional_tcn.py` | Checkpoint `models/regional_tcn/regional_tcn_best.pt`; metrics in `results/regional_tcn/regional_tcn_*.csv` | **Implemented & Checkpointed** | `[B, 64, 20]` dynamic + `[B, 129]` static -> point discharge or `128`-dim temporal embedding. |
| **XGBoost Baseline (Discharge)** | `src/models/xgboost_baseline.py`, `experiments/baseline/train_xgboost.py` | Saved test predictions `results/baseline/xgboost_test_predictions.csv.gz` & metrics `results/baseline/xgboost_*`; **no saved XGBoost discharge `.joblib` model file** in `models/` | **Implemented (Predictions Preserved, Weights Absent)** | Both `1980–2020` and `1999–2009` metrics reported in `results/comparison/final_model_comparison_summary.csv`. |
| **RiverGAT Spatial Encoder** | `src/models/river_gat.py`, `src/models/gat_config.py` | Checkpoints `models/gat/river_gat_encoder.pt`, `models/gat/edge_scaler.joblib` | **Implemented & Checkpointed** | `[N, 6]` node attributes + `[2, E]` edges + `[E, 4]` edge attributes -> `[N, 64]` spatial embedding. |
| **Option B: RegionalTCN + RiverGAT + QuantileHead** | `src/uncertainty/quantile_regression.py`, `experiments/quantile/train_quantile.py`, `experiments/quantile/generate_continuous_predictions.py` | Checkpoint `models/quantile/option_b_quantile_head_best.pt`; predictions `results/quantile/quantile_test_predictions.csv.gz`; metrics `results/quantile/option_b_*.csv` | **Implemented & Checkpointed** | Concatenates `[128]` RegionalTCN + `[64]` RiverGAT -> `192`-dim input -> non-crossing `[P10, P50, P90]`. |
| **Track A: Q98/Q95 Threshold Flood Risk** | `src/flood_risk/thresholds.py`, `risk_classifier.py`, `uncertainty_rules.py`, `experiments/flood_risk/` | `results/flood_risk/flood_risk_predictions.csv`, `risk_evaluation_summary.json`, `per_catchment_risk_metrics_q98.csv` | **Implemented & Active** | Rule-based benchmark translating Option B quantiles against regional Q95/Q98 thresholds. |
| **Track B1: Same-Day-Weather Classifier** | `src/flood_classifier/` (`feature_builder.py`, `folds.py`, `classifier.py`, `calibration.py`, `inference.py`, `label_generation.py`), `experiments/flood_classifier/` | `models/flood_classifier/best_classifier_bundle.joblib`, `random_forest_flood_classifier.joblib`, `xgboost_flood_classifier.joblib`, `regional_q98_estimator.joblib` | **Implemented & Checkpointed (Research Benchmark Only)** | **Audit finding:** uses observed day-$t$ weather (`PRCP_t`, etc.), making it non-operational when forecast-time day-$t$ meteorology is unavailable. Preserved as upper-bound research benchmark. |
| **Track B2: Strict $t-1$ Causal Classifier** | `src/flood_classifier/feature_builder.py` (`forcing_lag_days=1`), `experiments/flood_classifier_strict_t1/run_strict_t1_experiment.py` | `models/flood_classifier_strict_t1/best_strict_t1_bundle.joblib`, `xgboost_strict_t1_classifier.joblib`, `random_forest_strict_t1_classifier.joblib` | **Implemented & Checkpointed (Operational Causal Model)** | Uses 47 causal features strictly observable before day $t$ (discharges + $t-1$ shifted forcings/antecedent indices + static traits). |
| **Visualization & Demo Helpers** | `src/visualization/demo_data.py` | Reads `results/comparison/final_per_catchment_model_comparison.csv` & `results/quantile/quantile_test_predictions.csv.gz` | **Implemented & Active** | Reviewer demo helper for the 37 test catchments. |
| **Legacy Placeholder Stubs** | `src/models/lstm.py`, `src/models/gat.py`, `src/models/regional_tcn_gat.py` | None (empty / `NotImplementedError`) | **Unimplemented Placeholders** | Superseded by active modules (`xgboost_baseline.py`, `river_gat.py`, and Option B coupling in `quantile_regression.py`). Retained untouched or clearly documented as inactive stubs. |

---

## 2. Critical Audit Findings & Corrections Identified

1. **Same-Day Weather Leakage / Operational Availability Bug (Track B1 -> Track B2):**
   - Original `src/flood_classifier/feature_builder.py` (`forcing_lag_days=0`) included actual observed day-$t$ precipitation and meteorological variables. Because INDOFLOODS labels are daily calendar-day flood events, observed day-$t$ weather is not reliably known at forecast issuance time before day $t$.
   - **Resolution Status:** Preserved original benchmark untouched under `models/flood_classifier/` & `results/flood_classifier/`; implemented & executed strict causal `t-1` pipeline (`forcing_lag_days=1`, 47 features) under `models/flood_classifier_strict_t1/` & `results/flood_classifier_strict_t1/` with NWP forecast requirements documented in `NWP_FORECAST_REQUIREMENTS`.

2. **Calibration Distribution Shift Under Low Test Prevalence:**
   - Validation split flood prevalence (~2.29% across 13 matched gauges) differs substantially from the 3-catchment Narmada held-out test prevalence (~0.18% across 1980–2020; 0.14% in 1999–2009). Validation-fitted `IsotonicRegression` (`Val-Iso`) therefore produces inflated false alarms (~14.7% FAR at `0.21`) and weak test calibration (`Brier=0.0498`, `LogLoss=0.1464`, `ECE=0.0975` on strict `t-1` XGBoost), whereas `Train-OOF-Platt` achieves `Brier=0.00319`, `LogLoss=0.0212`, `ECE=0.0084` (`BSS=+0.0078`).
   - **Action Required:** End-to-end CLI (`src/predict.py`) must distinguish raw score, validation-isotonic **experimental risk score** (used with validation-selected thresholds `ALERT=0.21`, `HIGH_RISK=0.69`), and OOF Platt calibrated score without claiming calibrated probabilities under geographical shift.

3. **Period Mismatch in Discharge Model Comparison Table:**
   - `results/comparison/final_model_comparison_summary.csv` currently compares `Base TCN` and `Regional TCN` evaluated over `1980-2020 Available Record` directly alongside `Option B (Q50)` evaluated only on `1999-10-01 to 2009-09-30` (10 hydrological years).
   - **Action Required (Phase 2):** Execute a dedicated verification & unified period-matched comparison script (`experiments/baseline/verify_discharge_pipeline.py`) without altering existing outputs, computing uniform metrics over identical `1999–2009` and `1980–2020` evaluation windows where predictions exist, plus live inference verification on `RegionalTCN + RiverGAT + QuantileHead`.

4. **Missing End-to-End Unified Inference CLI (`src/predict.py`):**
   - Existing inference logic lives inside batch experiment scripts (`experiments/quantile/generate_continuous_predictions.py`, `experiments/flood_classifier/generate_flood_predictions.py`, `src/flood_classifier/inference.py`). There is no clean `src/predict.py` CLI taking `--catchment_id` and `--date` that runs discharge (`RegionalTCN + RiverGAT + QuantileHead`) -> causal `t-1` flood classifier -> two-tier risk output with explicit `UNKNOWN / INSUFFICIENT DATA` handling.
   - **Action Required (Phase 10):** Build `src/predict.py`, wire live checkpoints, enforce `forcing_lag_days=1` with zero same-day fallback, and test across held-out Narmada gauges and all 5 ungauged demo catchments.

5. **Outdated Repository Documentation (`README.md`):**
   - `README.md` still displays `Status: Under Development` and `Phase 1: Baselines (Next Step)`, omitting Option B, Track A, Track B strict `t-1`, and inference instructions.
   - **Action Required (Phase 14):** Update `README.md` with accurate current architecture, verified results, reproducible commands, and CLI usage.

6. **Path Configurability & Workspace Cleanliness:**
   - Static grep across `src/`, `configs/`, and `experiments/` found **0 hardcoded user paths** (`C:\Users`, `omend`, `Ayush`). Any raw dataset paths for optional raw INDOFLOODS/CAMELS-IND inspection should support configurable CLI args / `FLOOD_RAW_DIR` env / `configs/data_config.yaml`.

---

## 3. Dataset & Partition Inventory Summary

- **Catchment Splits (`configs/data_config.yaml`):** `169 Train / 36 Validation / 37 Held-out Test / 5 Operational Ungauged Demo`.
- **INDOFLOODS Matched Subsets (Observed from `results/flood_classifier_strict_t1/strict_t1_summary.json` & verified logs):**
  - Training matched gauges: `13` catchments across 5 hydrological folds.
  - Validation matched gauges: `13` catchments.
  - Held-out Test matched gauges: `3` Narmada Basin catchments (`12004`, `12020`, `12026`).
  - Operational Ungauged Demo catchments (no ground-truth flood labels): `05020`, `15029`, `17004`, `17010`, `17020`.
- **External NWP Archive Status:** No historical daily gridded NWP reforecast archive exists locally under `data/raw/`. Operational deployment uses strict causal $t-1$ features until real-time NWP forecasts are supplied.
