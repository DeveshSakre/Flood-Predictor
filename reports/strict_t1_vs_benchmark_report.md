# Strict `t-1` Operational Flood Classifier vs. Same-Day-Weather Research Benchmark

**Preservation & Scope Guarantee:**  
- **Original Same-Day-Weather Research Benchmark (`models/flood_classifier/`, `results/flood_classifier/`):** Completely preserved and untouched. Identified explicitly throughout this report as the **Same-Day-Weather Benchmark** (uses observed day-`t` CAMELS-IND meteorological forcing).
- **Upstream Discharge Checkpoints (`models/regional_tcn/`, `models/gat/`, `models/quantile/`):** Completely preserved and reused unchanged. Option B predictions (`q10, q50, q90`) for date `t` were already generated strictly from historical forcings `t-64..t-1`.
- **New Strict `t-1` Operational Experiment:** Implemented separately in [run_strict_t1_experiment.py](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/experiments/flood_classifier_strict_t1/run_strict_t1_experiment.py), saving checkpoints in `models/flood_classifier_strict_t1/` and results in `results/flood_classifier_strict_t1/`.

---

## 1. Resolving Forecast-Time Weather Availability

Local raw data under `data/raw/` contains only `CAMELS_IND_All_Catchments` (historical observed/reanalysis daily catchment-mean forcings) and `INDOFLOODS_dataset`. **No historical day-`t` NWP forecast archive is present locally**, so Approach 1 (NWP) is documented with explicit engineering data requirements and Approach 2 (Strict `t-1`-only classifier) is implemented and benchmarked end-to-end.

### A. Proposed Day-`t` NWP Forecast Data Requirements (Future Operational Upgrade)
To legally use forecast-day (`t`) meteorology at forecast issuance time (`< 00:00` of day `t`) without future observation leakage:
1. **Issuance & Lead-Time Alignment:** Meteorological forecasts issued on day `t-1` (e.g., 00 UTC or 12 UTC run) valid at 24h lead `[00:00..24:00]` of target day `t`.
2. **Spatial Aggregation:** Catchment-mean gridded fields averaged over CAMELS-IND basin polygons (`shapefiles_catchment/`), matching `catchment_mean_forcings` units.
3. **Required Daily Variables (`CAUSAL_FORCING_COLS`):**
   - `prcp(mm/day)` (24h accumulated precipitation forecast for day `t`, concatenated behind observed/assimilated `prcp[t-14..t-1]` to compute causal NWP-blended `3d/7d/14d` sums)
   - `tmax(C)`, `tmin(C)`, `rel_hum(%)`, `pet_gleam(mm/day)` (or NWP latent/sensible/radiation PET proxy)
   - `sm_lvl1(kg/m2)` .. `sm_lvl4(kg/m2)` (00 UTC initial land-surface analysis from `t-1`/`t` NWP initialization or forecast)
4. **Candidate Historical Reforecast Sources (`1980–2020` overlap):** IMD NWP (GFS/WRF operational archives over India), ECMWF TIGGE / IFS Control & Ensemble reforecasts, or NOAA GEFSv12 (`1980–2019` reforecast) for historical calibration.
5. **Anti-Domain-Shift Rule:** The ML classifier **must be trained on historical NWP reforecasts** (or bias-corrected ensemble forecasts)—never trained on noiseless observed day-`t` CAMELS-IND rainfall and then fed noisy NWP forecasts at deployment.

### B. Strict `t-1`-Only Causal Feature List (`47` Features, `forcing_lag_days = 1`)
Implemented in [feature_builder.py](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/src/flood_classifier/feature_builder.py) (`build_catchment_causal_features(..., forcing_lag_days=1)`), shifting all observed meteorology & soil moisture onto a contiguous daily calendar index by `+1` day (`forcing_mut` invariance verified in unit test `test_strict_lag1_zero_same_day_leakage`):
- **Option B Hydrological Forecast Features (Strictly `t-64..t-1` inputs → target `t`, `18` features):**  
  `q10`, `q50`, `q90`, `interval_width`, `relative_spread`, `q50_log1p`, `q90_log1p`, `specific_q50`, `specific_q90`, `q50_diff_1d`, `q50_diff_3d`, `q50_roll_3d_max`, `q50_roll_7d_max`, `q50_roll_7d_mean`, `q50_surge_30d`, `regional_q98_est`, `regional_risk_ratio`, `regional_q90_ratio`
- **Strict `t-1` Lagged Meteorological & Soil Moisture Features (`12` features, ZERO day-`t` observations):**  
  `prcp_lag1` (day `t-1`), `prcp_roll_3d_sum_lag1` (`[t-3..t-1]`), `prcp_roll_7d_sum_lag1` (`[t-7..t-1]`), `prcp_roll_14d_sum_lag1` (`[t-14..t-1]`), `tmax_lag1`, `tmin_lag1`, `rel_hum_lag1`, `pet_gleam_lag1`, `sm_lvl1_lag1`, `sm_lvl2_lag1`, `sm_lvl3_lag1`, `sm_lvl4_lag1`
- **Deterministic Target-Day Calendar Encoding (`2` features, known ahead without measurements):**  
  `sin_doy`, `cos_doy`
- **Static Physiographic & Anthropogenic Attributes (`15` approved `APPROVED_STATIC_SUBSET` features, excluding hydrological signatures):**  
  `ghi_area`, `elev_mean`, `slope_mean`, `dpsbar`, `p_mean`, `aridity_p_pet`, `num_dams`, `res_store_sum`, `soil_conductivity_top`, `soil_depth`, `sand_frac_top`, `clay_frac_top`, `trees_frac`, `crops_frac`, `built_area_frac`

---

## 2. Benchmark vs. Strict `t-1` Retrained Classifier Comparison

Retraining strictly on `t-1` features (`forcing_lag_days=1`) shifts XGBoost reliance toward lagged 3-day/7-day antecedent rainfall (`prcp_roll_7d_sum_lag1 = 16.0%`, `prcp_roll_3d_sum_lag1 = 8.4%`) and `q50`/`specific_q90` (`7.3%`/`5.3%`), **recovering nearly all discrimination lost when feeding `t-1` weather into the frozen same-day-weather model**:

| Experiment (`XGBoost`) | Weather Availability | Val PR-AUC (`Val-Iso` / `Raw`) | Val ROC-AUC (`Val-Iso` / `Raw`) | Test `1980–2020` PR-AUC (`Val-Iso` / `Raw`) | Test `1980–2020` ROC-AUC | Test `1999–2009` PR-AUC (`Val-Iso` / `Raw`) | Test `1999–2009` ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Same-Day-Weather Research Benchmark** *(Preserved)* | Day-`t` observed forcing (`not operational`) | 0.3017 / — | 0.9104 / — | **0.3397** / — | **0.9865** | **0.2206** / — | **0.9901** |
| **Diagnostics: Frozen Same-Day Model + `t-1` Shifted Weather** | `t-1` only (`mismatch`) | — | — | 0.1680 / — | 0.8753 | 0.0260 / — | 0.8351 |
| **Strict `t-1` Operational Classifier** *(New, Operationally Valid)* | **Strict `t-1` only (`<= t-1`)** | **0.3067 / 0.3142** | **0.9120 / 0.9083** | 0.1934 / **0.2798** | **0.9841 / 0.9866** | 0.0962 / **0.1508** | **0.9847 / 0.9858** |

*(Note: Strict `t-1` **Random Forest** achieves `Raw` `PR-AUC = 0.4504` [`1980–2020`] and `0.2549` [`1999–2009`], `ROC-AUC = 0.9802 / 0.9873`, whereas `Val-Isotonic` compresses top probabilities into tied steps [`0.2138 / 0.0867` PR-AUC]. Full metrics in [strict_t1_summary.json](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/flood_classifier_strict_t1/strict_t1_summary.json).)*

---

## 3. Probability Calibration Investigation Under Prevalence Shift

### A. Independent Non-Narmada 5-Fold OOF Calibration Audit
Training prevalence across the 5 independent train folds spans a **`12.3×` geographical range** (`Godavari 4.89%`, `EFRN/WFRN 1.63%`, `WFRS 0.87%`, `Krishna 0.59%`, `Subernarekha/EFRS 0.40%`), while Validation (`Cauvery + Tapi`) is uniformly high (`2.60%`). Evaluating 5-fold cross-fitted strict `t-1` XGBoost strictly within those non-Narmada basins ([independent_oof_calibration_study.csv](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/flood_classifier_strict_t1/independent_oof_calibration_study.csv)) demonstrates **without using Test labels** that Validation-fitted calibration fails on low-prevalence basins:
- **Fold 4 (`0.397%` prevalence — Subernarekha, Brahmani-Baitarani, EFRS):** `Raw` (`mean pred = 0.2473`, `Brier = 0.0736`, `ECE = 0.2433`), `Val-Platt` (`0.0587`, `Brier = 0.0160`, `ECE = 0.0548`), `Val-Isotonic` (`0.0565`, `Brier = 0.0115`, `ECE = 0.0526`), whereas **Leave-One-Fold-Out `Train-OOF Platt`** improves Brier to **`0.00397` (`ECE = 0.0085`, `LogLoss = 0.0278`)** and shifting `Val-Platt` to the independent remaining-train prior improves Brier to `0.00690` (`ECE = 0.0241`).
- **Fold 1 (`0.586%` prevalence — Krishna):** `Val-Isotonic` (`Brier = 0.0533`, `ECE = 0.1101`) vs. `LOFO Train-OOF Platt` (`Brier = 0.00591`, `ECE = 0.0155`, `LogLoss = 0.0363`).

### B. Held-Out Narmada Test: Raw vs. Independent Calibrators (No Validation-Only Calibration Claims)

| Strict `t-1` XGBoost Probability Variant | Independent Source Prior | Val Brier / LL / ECE | Test `1980–2020` Mean Pred (Ratio) / Brier / LL / ECE | Test `1999–2009` Mean Pred (Ratio) / Brier / LL / ECE |
|---|---|---|---|---|
| **Raw** (`uncalibrated`) | — | 0.03951 / 0.1900 / 0.1284 | 0.2281 (`70.6×`) / 0.10137 / 0.3268 / 0.2249 | 0.2163 (`157.4×`) / 0.09270 / 0.3062 / 0.2150 |
| **Val-Platt** *(Validation only)* | `2.60%` | 0.02111 / 0.0832 / 0.0038 | 0.1155 (`35.8×`) / 0.06697 / 0.1865 / 0.1123 | 0.1030 (`74.9×`) / 0.05904 / 0.1662 / 0.1016 |
| **Val-Isotonic** *(Validation only)* | `2.60%` | **0.02059 / 0.0801 / ~0.0** | 0.1007 (`31.2×`) / 0.04980 / 0.1464 / 0.0975 | 0.0901 (`65.6×`) / 0.04388 / 0.1309 / 0.0888 |
| **`Train-OOF-Platt`** *(Independent 5-fold OOF)* | `0.94%` | 0.02511 / 0.1146 / 0.0188 | **0.0116 (`3.6×`) / 0.00319 / 0.0212 / 0.0084** | **0.0109 (`7.9×`) / 0.00150 / 0.0151 / 0.0095** |
| **Val-Platt + Prior Shift → Train Prior** *(Independent)* | `0.94%` | 0.02188 / 0.0916 / 0.0144 | 0.0707 (`21.9×`) / 0.03028 / 0.0943 / 0.0674 | 0.0622 (`45.2×`) / 0.02641 / 0.0831 / 0.0608 |
| **Val-Platt + Prior Shift → Fold-4 Prior** *(Independent)* | `0.40%` | 0.02324 / 0.1071 / 0.0204 | 0.0406 (`12.6×`) / 0.01206 / 0.0494 / 0.0373 | 0.0354 (`25.8×`) / 0.01012 / 0.0425 / 0.0341 |
| *Diagnostic Oracle Shift Only (NOT Validated Blind)* | *Test prev* | — | *0.0348 (`10.8×`) / 0.00953 / 0.0423 / 0.0316* | *0.0151 (`11.0×`) / 0.00281 / 0.0182 / 0.0137* |

**Key Calibration Finding:** Even with oracle test-base-rate odds shift (`10.8×` ratio, `ECE = 0.0316`), `Val-Platt` stays slightly overconfident because Narmada rivers also have a steeper score-to-flood slope/offset than Cauvery/Tapi, whereas **independent `Train-OOF-Platt`** (fitted across diverse hydro-climatic folds `0.40%–4.89%`) achieves the best out-of-basin probability calibration (`Brier = 0.00319`, positive `BSS = +0.0078`, `ECE = 0.0084`), though its probabilities compress into `[0, 0.10]` (`t = 0.05` yields `91.1%` recall, `12.4%` precision, `2.09%` FAR, `8.7` alerts/yr, `88.1%` events on `1980–2020`). **Neither `Val-Isotonic` nor `Val-Platt` produces calibrated probabilities on Narmada; numeric scores must be paired with explicit operating-point documentation.**

---

## 4. Probability-Threshold Sensitivity (Validation-Selected vs. Fixed Reference Points)

Retaining fixed reference cutoffs **`0.11, 0.50, 0.61, 0.70, 0.80`** alongside **Validation-selected** thresholds for Strict `t-1` XGBoost (`Val-Isotonic`, full table with RF & `Train-OOF-Platt` in [threshold_sensitivity_strict_t1.csv](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/flood_classifier_strict_t1/threshold_sensitivity_strict_t1.csv)):

| Rule | Thr | Selection Source | Val Rec / Prec / FAR | Test `1980–2020` (`TP / FP / FN`) | `1980–2020` Rec / Prec / F1 / FAR | Alerts/Yr | `1980–2020` Events | `1999–2009` Rec / Prec / FAR | `1999–2009` Events |
|---|---:|---|---|---|---|---:|---:|---|---:|
| `val_max_f15` / `val_max_f2` | 0.10 | `VALIDATION_SELECTED` | 64.5% / 21.0% / 6.48% | `133 / 9,186 / 2` | 98.5% / 1.43% / 0.028 / 22.05% | 81.4 | 65/67 (97.0%) | 100% / 0.66% / 20.71% | 11/11 (100%) |
| `fixed_011` | **0.11** | `FIXED_REFERENCE` | 64.5% / 21.0% / 6.48% | `133 / 9,186 / 2` | 98.5% / 1.43% / 0.028 / 22.05% | 81.4 | 65/67 (97.0%) | 100% / 0.66% / 20.71% | 11/11 (100%) |
| `val_max_f1` / `val_far_le_050` | 0.14 | `VALIDATION_SELECTED` | 50.8% / 25.0% / 4.06% | `133 / 8,509 / 2` | 98.5% / 1.54% / 0.030 / 20.42% | 75.5 | 65/67 (97.0%) | 100% / 0.73% / 18.80% | 11/11 (100%) |
| `val_far_le_020` (≤2%) | 0.18 | `VALIDATION_SELECTED` | 32.8% / 33.5% / 1.74% | `133 / 7,205 / 2` | 98.5% / 1.81% / 0.036 / 17.29% | 64.1 | 65/67 (97.0%) | 100% / 0.87% / 15.61% | 11/11 (100%) |
| `val_far_le_010` (≤1%) | **0.21** | `VALIDATION_SELECTED` | 24.9% / 43.7% / 0.86% | `133 / 6,113 / 2` | 98.5% / 2.13% / 0.042 / 14.67% | 54.6 | 65/67 (97.0%) | 100% / 1.06% / 12.90% | 11/11 (100%) |
| `val_far_le_002` / `fixed_050` | **0.50** | `VAL_SEL / FIXED` | 11.1% / 71.2% / 0.12% | `131 / 2,989 / 4` | 97.0% / 4.20% / 0.080 / 7.17% | 27.3 | 64/67 (95.5%) | 93.3% / 2.04% / 6.17% | 11/11 (100%) |
| `fixed_061` | **0.61** | `FIXED_REFERENCE` | 10.3% / 72.9% / 0.10% | `131 / 2,735 / 4` | 97.0% / 4.57% / 0.087 / 6.56% | 25.0 | 64/67 (95.5%) | 93.3% / 2.19% / 5.74% | 11/11 (100%) |
| `val_far_le_001` (≤0.1%) | **0.69** | `VALIDATION_SELECTED` | 6.2% / 75.9% / 0.05% | `126 / 1,487 / 9` | **93.3% / 7.81% / 0.144 / 3.57%** | **14.1** | **61/67 (91.0%)** | 80.0% / 3.33% / 3.19% | 9/11 (81.8%) |
| `fixed_070` | **0.70** | `FIXED_REFERENCE` | 6.2% / 75.9% / 0.05% | `126 / 1,487 / 9` | 93.3% / 7.81% / 0.144 / 3.57% | 14.1 | 61/67 (91.0%) | 80.0% / 3.33% / 3.19% | 9/11 (81.8%) |
| `fixed_080` | **0.80** | `FIXED_REFERENCE` | 3.0% / 82.5% / 0.02% | `96 / 297 / 39` | 71.1% / 24.43% / 0.364 / 0.71% | **3.4** | 42/67 (62.7%) | 66.7% / 13.16% / 0.61% | 7/11 (63.6%) |

---

## 5. Experimental Two-Tier Alert Design (`ALERT` vs. `HIGH_RISK`)

> **Disclaimer:** `NORMAL`, `ALERT`, and `HIGH_RISK` below are **experimental ML classifier operating tiers** selected strictly from Validation FAR criteria (`Val FAR <= 1%` or `2%` for `ALERT`; `Val FAR <= 0.1%` for `HIGH_RISK`). They are **not official CWC flood warning levels**.

| Two-Tier Design (`Val-Selected`, XGBoost Strict `t-1`) | Split | `NORMAL` / `ALERT` / `HIGH_RISK` Share | Combined (`≥ ALERT`) Rec / FAR / Days-Yr / Events | `HIGH_RISK` Only Rec / Prec / FAR / Days-Yr / Events |
|---|---|---|---|---|
| **`Val FAR ≤ 1%` (`0.21`) → `Val FAR ≤ 0.1%` (`0.69`)** | **Val (`1980–2020`)** | `98.5% / 1.27% / 0.21%` | 24.9% / 0.86% / 5.4 / `317/994 (31.9%)` | 6.2% / 75.9% / 0.05% / 0.77 / `99/994` |
| **`Val FAR ≤ 1%` (`0.21`) → `Val FAR ≤ 0.1%` (`0.69`)** | **Test `1980–2020`** | `85.1% / 11.08% / 3.86%` | **98.5% / 14.67% / 54.6 / `65/67 (97.0%)`** | **93.3% / 7.81% / 3.57% / 14.1 / `61/67 (91.0%)`** |
| **`Val FAR ≤ 1%` (`0.21`) → `Val FAR ≤ 0.1%` (`0.69`)** | **Test `1999–2009`** | `87.0% / 9.72% / 3.30%` | **100.0% / 12.90% / 47.6 / `11/11 (100%)`** | **80.0% / 3.33% / 3.19% / 12.0 / `9/11 (81.8%)`** |
| **`Val FAR ≤ 2%` (`0.18`) → `Val FAR ≤ 0.1%` (`0.69`)** | **Test `1980–2020`** | `82.4% / 13.70% / 3.86%` | 98.5% / 17.29% / 64.1 / `65/67 (97.0%)` | 93.3% / 7.81% / 3.57% / 14.1 / `61/67 (91.0%)` |

For completeness, forward demonstration counts on the **5 operational ungauged catchments (`1980–2020`, `14,912` days each, NO ground-truth accuracy/labels)** under the primary `0.21 / 0.69` design yield: `05020` (`23 ALERT, 12 HIGH_RISK`), `15029` (`122 ALERT, 0 HIGH_RISK`), `17004` (`85 ALERT, 0 HIGH_RISK`), `17010` (`26 ALERT, 0 HIGH_RISK`), `17020` (`68 ALERT, 0 HIGH_RISK`).

---

## 6. Per-Catchment Strict `t-1` Test Results & Geographical Limitations

### A. `1980–2020` (Narmada Only — XGBoost Strict `t-1`, `Val-Isotonic`)

| Catchment (Station) | Flood Days (`N`) | PR-AUC | ROC-AUC | `@0.21` (`ALERT`) TP/FP/FN, Prec, FAR, Events | `@0.69` (`HIGH_RISK`) TP/FP/FN, Prec, FAR, Alerts/Yr, Events |
|---|---:|---:|---:|---|---|
| **`12004`** (Barmanghat) | 30 (`13,650`) | 0.1671 | 0.9928 | `30/1,713/0`, 1.72%, 12.58%, **`18/18` (`100%`)** | `30/619/0`, 4.62%, 4.54%, 17.4/yr, **`18/18` (`100%`)** |
| **`12020`** (Garudeshwar) | 20 (`13,983`) | 0.0938 | 0.9925 | `20/2,025/0`, 0.98%, 14.50%, **`12/12` (`100%`)** | `17/150/3`, 10.18%, 1.07%, 4.4/yr, **`11/12` (`91.7%`)** |
| **`12026`** (Hoshangabad) | 85 (`14,169`) | 0.2411 | 0.9769 | `83/2,375/2`, 3.38%, 16.86%, **`35/37` (`94.6%`)** | `79/718/6`, 9.91%, 5.10%, 20.5/yr, **`32/37` (`86.5%`)** |

### B. `1999–2009` Subset (Narmada Only — XGBoost Strict `t-1`, `Val-Isotonic`)

| Catchment (Station) | Flood Days (`N`) | PR-AUC | ROC-AUC | `@0.21` (`ALERT`) TP/FP/FN, Events | `@0.69` (`HIGH_RISK`) TP/FP/FN, Prec, FAR, Alerts/Yr, Events |
|---|---:|---:|---:|---|---|
| **`12004`** (Barmanghat) | 4 (`3,645`) | 0.0840 | 0.9912 | `4/396/0`, **`4/4` (`100%`)** | `4/151/0`, 2.58%, 4.15%, 15.5/yr, **`4/4` (`100%`)** |
| **`12020`** (Garudeshwar) | 1 (`3,628`) | 0.0105 | 0.9821 | `1/448/0`, **`1/1` (`100%`)** | `0/36/1`, 0.0%, 0.99%, 3.6/yr, **`0/1` (`0%`)** |
| **`12026`** (Hoshangabad) | 10 (`3,641`) | 0.1143 | 0.9771 | `10/562/0`, **`6/6` (`100%`)** | `8/161/2`, 4.73%, 4.43%, 17.0/yr, **`5/6` (`83.3%`)** |

**Explicit Limitations:** Results reflect **only `3` matched gauges (`12004`, `12020`, `12026`) within the Narmada basin**, and **`1999–2009` contains just `15` flood days (`11` discrete events)** across them (with `12020` having `1` event). Broad pan-Indian river generalization cannot be claimed from these 3 Narmada catchments alone.

![Strict t-1 Reliability Shift](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/flood_classifier_strict_t1/plots/strict_t1_calibration_shift.png)
![Strict t-1 vs Benchmark Trade-off](file:///C:/Users/Ayush%20PC/OneDrive/Desktop/Flood-Predictor-member4/results/flood_classifier_strict_t1/plots/strict_t1_vs_benchmark_tradeoff.png)
