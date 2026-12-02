# Flood Predictor — ML-Based Flood Prediction for Ungauged Rivers
## Final Technical Capstone Report

**Project Track:** End-to-End Hydrological Discharge & Operational Strict Causal Flood Risk Classification  
**Evaluation Basis:** Strictly Out-of-Sample Unseen Catchments (`169 Train / 36 Validation / 37 Held-Out Test / 5 Operational Ungauged Demo`)  
**Primary Inference Entrypoint:** `python -m src.predict --catchment_id <5-digit ID> --date <YYYY-MM-DD>`

---

## 1. Abstract

Predicting daily river discharge and issuing timely flood warnings in ungauged basins remains an unresolved operational challenge in Indian hydrology because physical rainfall-runoff parameters vary nonlinearly across catchments and continuous stage/streamflow observations are absent at ungauged sites. This capstone designs, verifies, and integrates a reproducible end-to-end machine learning system trained across 472 CAMELS-IND catchments and INDOFLOODS flood-event records. Continuous daily discharge prediction combines a **Regional Temporal Convolutional Network** (`RegionalTCN`, 64-day causal meteorological receptive field fused with 129 static catchment attributes), a directed **River-Network Graph Attention Network** (`RiverGAT`), and a non-crossing **Residual Quantile Regression Head** (`QuantileHead`, Option B) outputting physical `[P10, P50, P90]` m³/s discharge intervals with **0.0% quantile crossing**. Over a strictly period-matched 10-hydrological-year evaluation (`1999-10-01` to `2009-09-30`, 37 unseen test catchments, 135,161 catchment-days), Option B improves median Nash-Sutcliffe Efficiency (NSE) from `0.1936` (`RegionalTCN` alone) and `-3.0106` (`XGBoost Baseline`) to **`0.2344`**, lifts positive-NSE basin fraction from `64.86%` to **`81.08%`** (30/37), raises median Pearson *r* to **`0.7019`**, and achieves **`90.50%`** median 80%-interval coverage (PICP). On top of out-of-sample discharge forecasts, we separate three flood-risk tracks: **Track A** (statistical Q98/Q95 threshold baseline), **Track B1** (archived same-day-weather ML research benchmark), and **Track B2** (**strict $t-1$ causal operational classifier** using 47 strictly antecedent features without same-day observed weather). Across the 3 matched Narmada held-out test catchments (`12004`, `12020`, `12026`), the frozen strict $t-1$ XGBoost classifier achieves `ROC-AUC = 0.9841` (`0.9866` raw) and `PR-AUC = 0.2798` raw (`0.1934` Val-Iso) over `1980–2020` (135 flood days, 67 events), detecting **97.0% of flood events** (`65/67`) and **98.5% of flood days** (`133/135`) at the validation-selected `ALERT >= 0.21` tier (`FAR = 14.67%`), and **91.0% of events** (`61/67`) at `HIGH_RISK >= 0.69` (`FAR = 3.57%`, 14.09 alerts/catchment-year). We explicitly audit and disclose probability calibration shift under regional prevalence differences, the absence of a local historical NWP archive, and the 3-catchment Narmada test-label limitation.

---

## 2. Introduction & Problem Statement

- **Core Problem:** Traditional conceptual and hydrodynamic flood models require dense gauge networks for parameter calibration and cross-sectional bathymetry. Ungauged tributaries lack historical flow series at the target site, preventing both site-specific hydrological tuning and local statistical return-period calculation (such as empirical Q98/Q95 flood thresholds).
- **Project Objective:** Build an end-to-end ungauged prediction stack that accepts catchment physiography and meteorological time series, predicts continuous probabilistic streamflow quantiles (`Q10`, `Q50`, `Q90` in m³/s), and produces operational flood-event classification (`YES`/`NO`), risk scores, and screening categories (`NORMAL / ALERT / HIGH_RISK / UNKNOWN`) strictly transferable to unseen catchments.

---

## 3. Literature / Technical Context

Regionalized deep learning architectures (TCN/LSTM conditioned on static physiographic descriptors) outperform locally fitted baselines by transferring rainfall-runoff dynamics across hydrologically diverse basins. Combining temporal encoders with directed topological message passing (`RiverGAT` along HydroRIVERS upstream-to-downstream links) captures network accumulation, while pinball quantile regression (`QuantileHead`) provides sharp, non-crossing predictive bounds without distributional Gaussian assumptions. Crucially, operational flood warning requires strict temporal causality ($t-1$ weather cutoff or NWP forecast integration) and separation of ranking performance (ROC/PR-AUC) from prevalence-dependent probability calibration (Platt/isotonic scaling under base-rate shift).

---

## 4. System Architecture & End-to-End Pipeline

```text
Meteorology (t-64..t-1) [B, 64, 20] + Static Physiography [B, 129]
                  │
                  ▼
     Frozen RegionalTCN (mode='embedding') ──► [B, 128]
                  │
HydroRIVERS Reach Attributes [N, 6] & Directed Edges [2, E], [E, 4]
                  │
                  ▼
     Frozen RiverGAT (partition-isolated)  ──► [N, 64]
                  │
                  ▼ (Concat [B, 192])
     Frozen QuantileHead (Pinball Loss)    ──► Physical [Q10, Q50, Q90] (m3/s)
                  │
                  ▼ (+ 30-day Q50 dynamics + t-1 shifted weather/soil + RegionalQ98 + 15 static traits = 47 features)
     Frozen Strict t-1 XGBoost Classifier  ──► Raw Score & Val-Isotonic Risk Score
                  │
                  ▼ (Val FAR <= 1% / <= 0.1% Experimental Screening Tiers)
     Output: Flood (YES/NO/UNKNOWN) + Category (NORMAL / ALERT / HIGH_RISK / UNKNOWN)
```

- **Repository Modules:**
  - Data loading & train-only scaling: [`src/data/loaders.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/data/loaders.py), [`src/data/preprocessing.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/data/preprocessing.py)
  - Discharge models & uncertainty: [`src/models/tcn.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/models/tcn.py), [`src/models/regional_tcn.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/models/regional_tcn.py), [`src/models/xgboost_baseline.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/models/xgboost_baseline.py), [`src/models/river_gat.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/models/river_gat.py), [`src/uncertainty/quantile_regression.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/uncertainty/quantile_regression.py)
  - Track A threshold risk: [`src/flood_risk/thresholds.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_risk/thresholds.py), [`src/flood_risk/risk_classifier.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_risk/risk_classifier.py)
  - Track B flood classifier: [`src/flood_classifier/feature_builder.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_classifier/feature_builder.py), [`src/flood_classifier/classifier.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_classifier/classifier.py), [`src/flood_classifier/calibration.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_classifier/calibration.py), [`src/flood_classifier/folds.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_classifier/folds.py)
  - Operational CLI & engine: [`src/predict.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/predict.py)
  - Retained inactive legacy stubs (superseded): `src/models/lstm.py`, `src/models/gat.py`, `src/models/regional_tcn_gat.py` (audited in [`reports/CAPSTONE_AUDIT_REPORT.md`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/reports/CAPSTONE_AUDIT_REPORT.md)).

---

## 5. Datasets & Spatial Splits

| Dataset / Artifact | Coverage & Partition Breakdown | Usage |
|---|---|---|
| **CAMELS-IND** | 472 catchments (`1980-01-01` to `2020-12-31`): **169 Train**, **36 Validation**, **37 Held-Out Test** (19 Mahanadi, 18 Narmada), **5 Operational Ungauged Demo** (`05020, 15029, 17004, 17010, 17020`) | Daily meteorological forcings (20 features w/ cyclical calendar), 129 static descriptors, observed flow targets (train/evaluation only). |
| **HydroRIVERS / HydroBASINS** | 3 isolated directed subgraphs under `data/processed/graph/` (`169 train`, `36 val`, `37 test` nodes; 0 cross-partition edges) | 6 node attributes + 4 edge attributes for `RiverGAT`; unmapped demo basins use `cwc_area` + train-mean `0.0` node fallback with zero edges. |
| **INDOFLOODS** | 214 matched rows; 112 eligible supervised records (`67 SOURCE_GAUGED_TRAIN` across 8 basins, `15 HELD_OUT_GAUGED_VAL` in Cauvery=11 + Tapi=4, `3 HELD_OUT_GAUGED_TEST` strictly in Narmada `12004, 12020, 12026`, `15 EXCLUDED_UNGAUGED_NESTED`, `10 EXCLUDED_LOW_OBSERVATION`, `2 POSSIBLE_UNGAUGED_DEPLOYMENT`) | Daily binary flood-event labels generated strictly from INDOFLOODS flood peaks (`13 train` gauges / 732,576 rows across 5 folds, `13 val` / 152,305 rows, `3 test` / 41,802 rows `1980–2020` & 10,914 rows `1999–2009`). |

---

## 6. Preprocessing & Anti-Leakage Architecture

All automated checks verified in [`results/audit/comprehensive_audit_results.json`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/audit/comprehensive_audit_results.json):
- **Partition & OOF Disjointness:** Exact `169 / 36 / 37 / 5` disjointness (`0` overlap across all pairs). `oof_fold_assignments.csv` assigns all `169` train catchments across 5 folds (`25, 41, 50, 15, 38`), with `0` overlap with `val`, `test`, or `demo`.
- **Train-Only Scaling:** Dynamic and static scalers under `data/processed/scalers/` and target scaling (`mean = 178.8059 m³/s`, `std = 1343.6230 m³/s`) fitted strictly on training catchments.
- **Static & Target Leakage Guard:** Zero CAMELS-IND streamflow signatures (`camels_ind_hydro.csv`, `q_mean`, `runoff_ratio`, `bfi`, observed discharge) appear in either Option B's 129 static attributes (`zero_static_target_leakage = true`) or the classifier's 47 features (`assert_no_target_leakage()`).
- **Complete Narmada Exclusion:** `other_narmada_in_train = []` and `other_narmada_in_val = []` — zero Narmada gauges appear in training or validation.
- **5-Fold OOF Independence:** Fold-$k$ Option B forecasts (`results/flood_classifier/cache/oof_fold_0..4.csv.gz`) were trained independently on the 4 remaining training folds, preventing optimistic in-sample discharge leakage into the flood classifier.

---

## 7. Modeling Approaches — Discharge Prediction

1. **Base TCN (`src/models/tcn.py`):** Causal dilated 1D convolutions over 64-day dynamic sequences (`20` features); lacks static conditioning. Weight `.pt` file is not archived in `models/`, so only committed `1980–2020` metrics are retained.
2. **RegionalTCN (`src/models/regional_tcn.py`):** Fuses 64-day dynamic convolutions with 129 static physiographic descriptors; provides `128`-dim catchment-conditioned temporal embeddings (`models/regional_tcn/regional_tcn_best.pt`).
3. **XGBoost Baseline (`src/models/xgboost_baseline.py`):** Tabular gradient-boosted trees with lagged/rolling meteorological features + static descriptors; weight binary not archived, predictions saved in `results/baseline/xgboost_test_predictions.csv.gz`.
4. **RiverGAT (`src/models/river_gat.py`):** Multi-head Graph Attention encoder (`models/gat/river_gat_encoder.pt`) mapping 6 reach descriptors and 4 edge routing features to a `64`-dim spatial embedding per node.
5. **Option B (`RegionalTCN + RiverGAT + QuantileHead`):** Concatenates `[128]` temporal + `[64]` spatial representations (`192`-dim) into `QuantileHead` (`4` residual blocks, hidden `256`, dropout `0.10`, pinball loss) enforcing strict non-crossing `P10 <= P50 <= P90` via softplus gaps (`models/quantile/option_b_quantile_head_best.pt`).

---

## 8. Unified Discharge Verification & Period-Matched Results

To eliminate period mismatch in earlier summary tables, [`experiments/baseline/verify_discharge_pipeline.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/experiments/baseline/verify_discharge_pipeline.py) ran live forward verification across all **37 held-out test catchments** (`135,161` daily steps over `1999-10-01` to `2009-09-30`), confirming exact reproduction of `results/quantile/quantile_test_predictions.csv.gz` (`max |ΔQ50| = 0.00293 m³/s`, `max |ΔQ90| = 0.00781 m³/s`, `0` quantile crossings).

### Table 8.1 — Verified Discharge Benchmark (Period-Matched & Full Record, 37 Test Catchments)

| Model | Evaluation Period | N Basins | Median NSE | Mean NSE | Median KGE | Median r | Median RMSE (m³/s) | Median High-Flow NSE | NSE > 0 (%) | NSE > 0.5 (%) | PICP 80% / MPIW |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Option B (Q50 + P10/P90)** | `1999-10-01` to `2009-09-30` (Matched) | 37 | **0.2344** | **-0.2914** | **0.2794** | **0.7019** | **245.96** | **-0.0828** | **81.08%** (30/37) | **21.62%** (8/37) | **90.50% / 185.09 m³/s** |
| **RegionalTCN (Live Ckpt)** | `1999-10-01` to `2009-09-30` (Matched) | 37 | 0.1936 | -2.1544 | 0.1981 | 0.6854 | 264.51 | -0.1244 | 64.86% (24/37) | 21.62% (8/37) | N/A |
| **XGBoost Baseline** | `1999-10-01` to `2009-09-30` (Matched) | 37 | -3.0106 | -45.4230 | -5.4082 | 0.5929 | 562.52 | -0.3821 | 24.32% (9/37) | 2.70% (1/37) | N/A |
| **RegionalTCN (Committed)** | `1980-01-01` to `2020-12-31` (Full) | 37 | 0.2072 | -1.9023 | 0.2253 | 0.6844 | 239.34 | -0.0283 | 70.27% (26/37) | 24.32% (9/37) | N/A |
| **Base TCN (Committed)** | `1980-01-01` to `2020-12-31` (Full) | 37 | 0.1498 | -0.0612 | -0.0815 | 0.6315 | 230.76 | -0.1885 | 83.78% (31/37) | 5.41% (2/37) | N/A |
| **XGBoost Baseline** | `1980-01-01` to `2020-12-31` (Full) | 37 | -3.2423 | -29.9061 | -5.6373 | 0.6137 | 564.35 | -0.3245 | 24.32% (9/37) | 2.70% (1/37) | N/A |
| **Option B (3 Narmada Test Gauges)** | `1980-01-01` to `2020-12-31` (Subset) | 3 | 0.6230 | 0.5842 | 0.4156 | 0.8243 | 984.15 | 0.3858 | 100.0% (3/3) | 66.67% (2/3) | 40.82% / 1119.64 m³/s |

- **Ablation Proof (1999–2009 strict match):** Adding `RiverGAT + QuantileHead` over `RegionalTCN` increases Median NSE by `+0.0408` (`0.1936 -> 0.2344`), prevents catastrophic negative-NSE outliers (`Mean NSE: -2.1544 -> -0.2914`), increases catchments with NSE > 0 from `24/37` to `30/37`, and delivers well-covered prediction intervals (`90.50%` median PICP; `69.67%` high-flow PICP).

---

## 9. Track A: Threshold-Based Flood Risk Baseline

Track A ([`results/flood_risk/risk_evaluation_summary.json`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/flood_risk/risk_evaluation_summary.json)) translates Option B quantiles using pre-1999 statistical Q98/Q95 proxies (`ALERT >= 0.7 * thr`, `HIGH_RISK >= 1.0 * thr`). Across 34 valid test catchments (`1999–2009`, 119,033 days, 1,977 statistical high-risk days), Q98 point rule reaches `Precision = 0.3640`, `Recall = 0.4385`, `F1 = 0.3978`, `FAR = 0.0129`. Against ground-truth INDOFLOODS labels on the 3 Narmada test gauges (`1999–2009`, 15 flood days / 11 events):
- **Track A (Pre-1999 Q98 >= 1.0):** `Recall = 0.6667`, `Events = 7/11`, `Precision = 0.2041`, `F1 = 0.3125`, `FAR = 0.00358`, `PR-AUC = 0.3956`.
- **Track A (Pre-1999 Q95 >= 1.0):** `Recall = 0.8667`, `Events = 10/11`, `Precision = 0.0450`, `F1 = 0.0855`, `FAR = 0.02532`, `PR-AUC = 0.2027`.
- **Critical Limitation:** Track A cannot operate on true ungauged basins lacking pre-1999 streamflow observations unless a regionalized proxy is substituted.

---

## 10. Track B: Trained ML Flood Classification Framework

1. **INDOFLOODS Ground-Truth Labels:** Daily binary targets (`0/1`) mapped exclusively from verified INDOFLOODS event dates across 13 train catchments (732,576 days; 6,909 flood days; **0.943%** prevalence), 13 validation catchments (152,305 days; 3,964 flood days; **2.603%** prevalence), and 3 Narmada test catchments (`12004, 12020, 12026`: 41,802 days / 135 flood days / 67 events in `1980–2020`, **0.323%** prevalence; 10,914 days / 15 flood days / 11 events in `1999–2009`, **0.137%** prevalence).
2. **Same-Day Benchmark (Track B1 — Non-Operational Research Upper Bound):** Saved untouched under `models/flood_classifier/` and `results/flood_classifier/`. Uses 47 features including observed day-$t$ meteorology (`prcp(mm/day)`, `tmax(C)`, soil moisture at $t$). Achieves `XGBoost` `PR-AUC = 0.3397`, `ROC-AUC = 0.9865` on `1980–2020` test and `PR-AUC = 0.2206`, `ROC-AUC = 0.9901` on `1999–2009` (`98.5%` day recall, `65/67` events at threshold `0.11`). **Because day-$t$ observed weather is unavailable before flood day $t$, Track B1 is retained solely as a research upper bound.**
3. **Strict $t-1$ Causal Operational Model (Track B2):** Implemented in [`src/flood_classifier/feature_builder.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_classifier/feature_builder.py) (`forcing_lag_days=1`) and saved under `models/flood_classifier_strict_t1/best_strict_t1_bundle.joblib`. Combines 15 Option B discharge & dynamic features, 3 `RegionalQ98Estimator` features, 12 strictly lagged (`_lag1`) meteorological/soil features, 2 deterministic day-$t$ calendar encodings (`sin_doy`, `cos_doy`), and 15 unscaled physiographic traits = **47 causal features**.
4. **NWP Data Requirements & Access Audit:** Web search and repository inspection confirm no free multi-decadal 1980–2020 local Indian NWP archive exists (NOAA GEFSv12 `s3://noaa-gefs-retrospective/` starts in 2000; IMD historical GRIB archives are not available via an open 1980–2020 programmatic API). Consequently, the operational model relies exclusively on strict $t-1$ causality until live IMD/GFS 24h forecast inputs are coupled and calibrated.

---

## 11. Track B2 Verification, Calibration Shift & Two-Tier Alert Design

### Table 11.1 — Strict $t-1$ XGBoost vs Same-Day Benchmark Comparison

| Experiment & Model | Val PR-AUC | Val ROC-AUC | Test 1980–2020 PR-AUC | Test 1980–2020 ROC-AUC | Test 1999–2009 PR-AUC | Test 1999–2009 ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **Track B1: Same-Day XGBoost (Val-Iso, Non-Op)** | N/A | N/A | 0.3397 | 0.9865 | 0.2206 | 0.9901 |
| **Track B2: Strict $t-1$ XGBoost (Raw Score)** | **0.3142** | 0.9083 | **0.2798** | **0.9866** | **0.1508** | 0.9858 |
| **Track B2: Strict $t-1$ XGBoost (Val-Isotonic)** | 0.3067 | **0.9120** | 0.1934 | 0.9841 | 0.0962 | 0.9847 |
| **Track B2: Strict $t-1$ Random Forest (Raw)** | 0.2538 | 0.8919 | **0.4504** | 0.9802 | **0.2549** | **0.9873** |

*Key Causal Insight:* Removing day-$t$ weather reduces `1980–2020` XGBoost `PR-AUC` from `0.3397` to `0.2798` (`Raw`), while `ROC-AUC` remains nearly identical (`0.9866` vs `0.9865`). Note that validation selection chose XGBoost (`Val PR-AUC = 0.3142` vs RF `0.2538`).

### Table 11.2 — Calibration Audit Under Geographical Prevalence Shift (`1980–2020` Test, Strict $t-1$ XGBoost)

| Calibration Variant | Observed Test Prev. | Mean Pred Prob | Brier Score | Brier Skill Score | Log Loss | ECE (10-bin) |
|---|---:|---:|---:|---:|---:|---:|
| **Raw Score** | 0.323% | 22.81% | 0.10137 | -30.49 | 0.3268 | 0.2249 |
| **Val-Platt** | 0.323% | 11.55% | 0.06697 | -19.81 | 0.1865 | 0.1123 |
| **Val-Isotonic (Rank Score Only)** | 0.323% | 10.07% | 0.04980 | -14.47 | 0.1464 | 0.0975 |
| **Train-OOF-Platt (0.94% base)** | 0.323% | **1.16%** | **0.00319** | **+0.0078** | **0.0212** | **0.0084** |

- **Scientific Conclusion:** Validation isotonic calibration fits validation prevalence (`2.60%`) and **does not transfer as a calibrated probability** to the `0.32%`-prevalence Narmada test catchments (`ECE = 0.0975`). Leave-One-Fold-Out (LOFO) study across training basins (`results/flood_classifier_strict_t1/independent_oof_calibration_study.csv`) confirms `lofo_train_platt` yields substantially lower Brier score (`0.00397` on Fold 4, `0.00591` on Fold 1, `0.00851` on Fold 0) than unshifted `val_isotonic`. Therefore, `src/predict.py` exposes `Val-Isotonic` strictly as an **experimental screening risk score**, never claiming calibrated true flood probabilities under regional shift.

### Table 11.3 — Validation-Selected Threshold Sensitivity & Two-Tier Screening (`Strict t-1 XGBoost Val-Iso`)

| Threshold & Selection Rule | Val 1980–2020 Rec / Prec / FAR | Test 1980–2020 Confusion (`TP / FP / FN / TN`) | Test 1980–2020 Rec / Prec / FAR | Events ($\pm 1$d) `1980–2020` | Test 1999–2009 Rec / Events | Alerts / yr (`1980–2020`) |
|---|---|---|---|---|---|---:|
| `0.10` (`Val Max F1.5/F2`) | 64.5% / 21.0% / 6.48% | `133 / 9,186 / 2 / 32,481` | 98.5% / 1.43% / 22.05% | `65/67` (97.0%) | 100% (`11/11`) | 81.43 |
| **`0.21` (`ALERT`, `Val FAR <= 1%`)** | 24.9% / 43.7% / 0.86% | `133 / 6,113 / 2 / 35,554` | **98.5%** / 2.13% / 14.67% | **`65/67`** (97.0%) | **100%** (`11/11`) | 54.58 |
| `0.50` (`Fixed / Val FAR <= 0.2%`) | 11.1% / 71.2% / 0.12% | `131 / 2,989 / 4 / 38,678` | 97.0% / 4.20% / 7.17% | `64/67` (95.5%) | 93.3% (`11/11`) | 27.26 |
| `0.61` (`Fixed Reference`) | 10.3% / 72.9% / 0.10% | `131 / 2,735 / 4 / 38,932` | 97.0% / 4.57% / 6.56% | `64/67` (95.5%) | 93.3% (`11/11`) | 25.04 |
| **`0.69` (`HIGH_RISK`, `Val FAR <= 0.1%`)** | 6.2% / 75.9% / 0.053% | `126 / 1,487 / 9 / 40,180` | **93.3%** / 7.81% / **3.57%** | **`61/67`** (91.0%) | 80.0% (`9/11`) | **14.09** |
| `0.80` (`Fixed Reference`) | 3.0% / 82.5% / 0.017% | `96 / 297 / 39 / 41,370` | 71.1% / **24.43%** / **0.71%** | `42/67` (62.7%) | 66.7% (`7/11`) | **3.43** |

- **Two-Tier Operational Design (`ALERT >= 0.21`, `HIGH_RISK >= 0.69`):** Preserves `97.0%` event detection (`65/67`, `11/11` in `1999–2009`) at `ALERT` while separating high-confidence `HIGH_RISK` escalations that cut test false alarms by **4.1x** (`6,113 -> 1,487` FP days; `54.58 -> 14.09` alerts/catchment-year).
- **Per-Catchment Test Performance (`1980–2020`, `ALERT = 0.21` / `HIGH_RISK = 0.69`):**
  - **`12004` (Barmanghat, 30 flood days, 18 events):** `18/18` events detected (`100%`), `ROC-AUC = 0.9928`, `PR-AUC = 0.1671`, `0.21` Precision `1.72%`, `0.69` Precision `4.62%` (`17.4` alerts/yr).
  - **`12020` (Garudeshwar, 20 flood days, 12 events):** `12/12` events (`0.21`) / `11/12` (`0.69`), `ROC-AUC = 0.9925`, `PR-AUC = 0.0938`, `0.69` Precision `10.18%` (`4.36` alerts/yr).
  - **`12026` (Hoshangabad, 85 flood days, 37 events):** `35/37` events (`0.21`, `94.6%`) / `32/37` (`0.69`, `86.5%`), `ROC-AUC = 0.9769`, `PR-AUC = 0.2411`, `0.69` Precision `9.91%` (`20.5` alerts/yr).
- **Precision Paradox Explanation:** At `0.14%–0.32%` base rates (e.g., `15` flood days in `10,914` days in `1999–2009`), even a classifier with `98.5%` recall and `3.57%` FAR produces `7.81%` precision because `(135 Flood Days)` are outnumbered `308:1` by non-flood days. At `14` alerts/catchment-year during monsoon onset, the model acts as a conservative seasonal screening trigger rather than a precision point detector.

---

## 12. Operational Ungauged Demonstration & End-to-End CLI

- **Long-Record Forward Screening (`1980–2020`, `14,912` valid days each, NO ground-truth labels fabricated):**
  - `05020`: `14,877 NORMAL`, `23 ALERT`, `12 HIGH_RISK` (mean risk `0.0121`, max `0.7056`)
  - `15029`: `14,790 NORMAL`, `122 ALERT`, `0 HIGH_RISK` (mean risk `0.0364`, max `0.3803`)
  - `17004`: `14,827 NORMAL`, `85 ALERT`, `0 HIGH_RISK` (mean risk `0.0273`, max `0.6897`)
  - `17010`: `14,886 NORMAL`, `26 ALERT`, `0 HIGH_RISK` (mean risk `0.0150`, max `0.6897`)
  - `17020`: `14,844 NORMAL`, `68 ALERT`, `0 HIGH_RISK` (mean risk `0.0145`, max `0.6897`)
- **Verified Live CLI Output (`python -m src.predict`):**
  - `12026` (`2005-08-18`, TEST): `Q10/Q50/Q90 = 123.6 / 1219.1 / 4511.3 m³/s` | Risk `0.4921` | Flood **`YES`** | Tier **`ALERT`**
  - `12004` (`2006-08-05`, TEST): `Q10/Q50/Q90 = 73.7 / 315.9 / 849.5 m³/s` | Risk `0.2971` | Flood **`YES`** | Tier **`ALERT`**
  - `05020, 15029, 17004, 17010, 17020` (`2005-08-18`, UNGAUGED_DEMO): All `OK`, `NORMAL` (`Q50 = 2.6–37.6 m³/s`, `Risk = 0.0047–0.0912`)
  - `12026` (`1980-01-05`, insufficient `<64`d history): `STATUS = UNKNOWN / INSUFFICIENT DATA`, Flood **`UNKNOWN`**, Tier **`UNKNOWN`**

---

## 13. Automated Verification & Testing Suite

All **84 automated tests** across all 12 test modules passed cleanly (`84 passed, 0 failed, 0 skipped in 40.26s`, log archived at [`results/logs/pytest_full_suite.log`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/logs/pytest_full_suite.log)):
- Discharge model contracts (`test_tcn.py`, `test_regional_tcn.py`, `test_xgboost.py`, `test_gat.py`, `test_quantile_regression.py`)
- Spatial & data pipeline integrity (`test_data_loading.py`, `test_preprocessing.py`, `test_graph.py`, `test_metrics.py`, `test_demo.py`)
- Flood risk & classification (`test_flood_risk.py`, `test_flood_classifier.py`)
- New end-to-end strict causal CLI & invariance suite ([`tests/test_end_to_end_predict.py`](file:///c:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/tests/test_end_to_end_predict.py)): proves exact bit-for-bit invariance when day-$t$ observed weather is corrupted (`+99999.0`) or deleted, non-crossing intervals, and `UNKNOWN` safety on `<64`-day lookback, NaN forcings, invalid IDs, and invalid dates.

---

## 14. Key Limitations & Operational Disclaimers

1. **Geographical Limitation on Flood Labels:** INDOFLOODS ground-truth event labels match only **3 Narmada test gauges** (`12004, 12020, 12026`, `0` Mahanadi test gauges). Furthermore, `1999–2009` contains only **15 flood days (11 events)**. Broad all-India generalization cannot be claimed without additional labeled test basins.
2. **Non-CWC Experimental Categories:** `NORMAL / ALERT / HIGH_RISK / UNKNOWN` are ML risk-screening categories tuned via validation FAR heuristics, **not** official Central Water Commission (CWC) Danger/Warning/Extreme flood levels.
3. **Calibration Shift:** Validation isotonic calibration overpredicts probabilities on low-prevalence Narmada gauges; `Train-OOF-Platt` reduces Brier/ECE by an order of magnitude (`0.0498 -> 0.00319`). Real deployment requires local base-rate adjustment or NWP-coupled ensemble calibration.
4. **Archived Non-Checkpointed Baselines:** `Base TCN` and `XGBoostBaseline` discharge weight files were not saved under `models/` during earlier phases; their regression results are preserved via archived prediction/metric CSVs.
5. **Unmapped Ungauged Graph Approximation:** The 5 operational demo catchments lack HydroRIVERS IDs and therefore receive isolated-node `RiverGAT` embeddings (`cwc_area` scaled for `UPLAND_SKM`, `0.0` standardized fallback elsewhere).

---

## 15. Future Work & Deployment Readiness

1. Couple live 24h NWP forecast APIs (IMD GFS/WRF, NOAA GEFSv12, or ECMWF) matching `NWP_FORECAST_REQUIREMENTS` and train/recalibrate directly on historical NWP forecasts rather than observed meteorology.
2. Expand labeled test validation across Mahanadi, Godavari, and Krishna gauges as open flood-stage records become available.
3. Package Option B and Strict $t-1$ XGBoost behind a batch inference service with automated daily gauge/NWP ingestion and drift monitoring.
