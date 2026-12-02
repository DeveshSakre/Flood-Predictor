# INDOFLOODS Dataset Audit, Station Matching & OOF Fold Verification Report

**Database:** `data/raw/INDOFLOODS_dataset/` (Kuntla & Saharia, 2025, *BAMS*)
**Verification Status:** Audit, Multi-Criteria Station Matching, Record Comparability & 5-Fold Leakage Checks Complete

---

## 1. INDOFLOODS Dataset Inventory
- **Total Gauge Metadata Entries:** `214` (`155` Open, `59` Restricted Ganga/Brahmaputra)
- **Total Flood Events:** `4,548` across `155` Open gauges (`1965-07-21` to `2020-09-28`)
- **Events in CAMELS-IND Horizon (1980–2020):** `3,923`
- **Thresholds:** Official CWC `Warning Level` and `Danger Level` in `metadata_indofloods.csv` are **water stage in meters (m)**, not volumetric discharge (m³/s).
- **Non-Flood Observations:** Not shipped directly; constructed via strict observation-coverage gating against CAMELS-IND `streamflow_observed.csv` and INDOFLOODS `[Start_date, End_date]`.

---

## 2. Multi-Criteria CAMELS-IND Station Matching (`indofloods_camels_matching.csv`)
Stations were verified on coordinate proximity, station name similarity, river/tributary similarity, basin consistency, drainage area agreement, and ambiguity/duplicate flags:
- **HIGH confidence:** `109` INDOFLOODS gauges
- **MEDIUM confidence:** `3` INDOFLOODS gauges
- **LOW confidence (excluded):** `2` INDOFLOODS gauges
- **UNMATCHED (Restricted or > 5 km):** `100` INDOFLOODS gauges
- **Duplicate CAMELS entries merged by union:** `13010` (`gauge-636` & `gauge-562`) and `14012` (`gauge-208` & `gauge-294`).

### Eligible Matches (`HIGH` + `MEDIUM`) by Partition
|                                          |   unique_camels_catchments |
|:-----------------------------------------|---------------------------:|
| ('EXCLUDED_LOW_OBSERVATION', 'HIGH')     |                         10 |
| ('EXCLUDED_UNGAUGED_NESTED', 'HIGH')     |                         15 |
| ('HELD_OUT_GAUGED_TEST', 'HIGH')         |                          3 |
| ('HELD_OUT_GAUGED_VAL', 'HIGH')          |                         13 |
| ('HELD_OUT_GAUGED_VAL', 'MEDIUM')        |                          1 |
| ('POSSIBLE_UNGAUGED_DEPLOYMENT', 'HIGH') |                          2 |
| ('SOURCE_GAUGED_TRAIN', 'HIGH')          |                         64 |
| ('SOURCE_GAUGED_TRAIN', 'MEDIUM')        |                          2 |

---

## 3. Cross-Dataset Hydrological Comparability (`indofloods_camels_record_comparability.csv`)
- **Catchments compared:** `110` eligible matched gauges
- **Median event-day observation overlap with CAMELS-IND `streamflow_observed.csv`:** `87.14%`
- **Median Peak Discharge correlation (`Peak Discharge Q (cumec)` vs CAMELS-IND daily max within ±1d):** `1.0000`
- **Median CAMELS daily / INDOFLOODS peak discharge ratio:** `1.000`

---

## 4. Daily Label Summary (1980–2020, ±1-Day Boundary Buffer, Max Event Duration ≤ 60d)
- Events > 60 days (1.24% of events, e.g., 2,531–11,147d datum-shifted records at `Musiri` and `Yelli`) are excluded (`EXCLUDED_ANOMALOUS_DURATION`, `y_flood=-1`) from both positive and negative sets.
| partition_status             |   n_catchments |   total_days |   flood_days |   non_flood_days |   excluded_days |   excluded_buffer |   excluded_anomalous_duration |   excluded_outside_window |   excluded_missing_obs |   flood_prevalence_pct |
|:-----------------------------|---------------:|-------------:|-------------:|-----------------:|----------------:|------------------:|------------------------------:|--------------------------:|-----------------------:|-----------------------:|
| EXCLUDED_LOW_OBSERVATION     |             10 |       149760 |          306 |             7437 |          142017 |               110 |                           153 |                    116437 |                  25317 |               3.95196  |
| EXCLUDED_UNGAUGED_NESTED     |             15 |       224640 |          515 |                0 |          224125 |               145 |                           318 |                    199148 |                  24514 |             100        |
| HELD_OUT_GAUGED_TEST         |              3 |        44928 |          135 |            41859 |            2934 |               134 |                             0 |                       688 |                   2112 |               0.321474 |
| HELD_OUT_GAUGED_VAL          |             14 |       209664 |         3964 |           148981 |           56719 |              1870 |                         11515 |                     27208 |                  16126 |               2.59178  |
| POSSIBLE_UNGAUGED_DEPLOYMENT |              2 |        29952 |            6 |                0 |           29946 |                10 |                             0 |                     28477 |                   1459 |             100        |
| SOURCE_GAUGED_TRAIN          |             66 |       988416 |         6909 |           728035 |          253472 |              3895 |                         14474 |                    157543 |                  77560 |               0.940072 |

### Held-Out Test Split (`1999-10-01` to `2009-09-30` Comparison Window)
| partition_status     |   n_catchments |   total_days |   flood_days |   non_flood_days |   excluded_days |   excluded_buffer |   excluded_anomalous_duration |   excluded_outside_window |   excluded_missing_obs |   flood_prevalence_pct |
|:---------------------|---------------:|-------------:|-------------:|-----------------:|----------------:|------------------:|------------------------------:|--------------------------:|-----------------------:|-----------------------:|
| HELD_OUT_GAUGED_TEST |              3 |        10959 |           15 |            10899 |              45 |                22 |                             0 |                         0 |                     23 |               0.137438 |

> [!WARNING]
> **Geographical Limitation of Held-Out Test Evaluation:** Only **3 matched Narmada catchments** (`12004`, `12020`, `12026`) out of the 37 test catchments have INDOFLOODS ground-truth event labels (`0` Mahanadi test catchments match). Over `1999–2009`, those 3 catchments contain only **11 flood events (15 flood days)**. Both `1980–2020` (`67` events / `135` flood days) and `1999–2009` must be reported separately with event-level counts and metric uncertainty, without claiming pan-India generalization.

---

## 5. 5-Fold Basin-Grouped OOF Assignment & Leakage Verification
- **Gauge ID overlap across folds:** `0`
- **Shared `river_basin` across folds:** `0`
- **Shared `connectivity_group` across folds:** `0`
- **Shared HydroBASINS `MAIN_BAS` across folds:** `0`
- **Cross-fold directed river edges (`edges_train.csv`):** `0`
- **Cross-fold station pairs < 10 km:** `0`
- **ALL HYDROLOGICAL INDEPENDENCE CHECKS PASSED:** `True`

|   oof_fold |   n_catchments |   n_indo_matched |   n_indo_events_1980_2020 | basins                                               |
|-----------:|---------------:|-----------------:|--------------------------:|:-----------------------------------------------------|
|          0 |             25 |               22 |                       873 | WFRS                                                 |
|          1 |             41 |               21 |                       406 | Krishna                                              |
|          2 |             50 |                4 |                       332 | Godavari                                             |
|          3 |             15 |                9 |                       227 | EFRN, WFRN                                           |
|          4 |             38 |               10 |                       226 | Brahmani-Baitarani, EFRS, Mahi, Pennar, Subernarekha |

> [!IMPORTANT]
> **Fold-Isolated Preprocessing & Model Rule for OOF Training:** Because `data/processed/scalers/` and `models/gat/river_gat_encoder.pt` were previously fitted across all 169 training catchments, the upcoming OOF training pipeline will fit fold-specific dynamic/static/node/edge scalers, fold-specific `RiverGAT` weights, fold-specific `RegionalTCN` weights, and fold-specific `QuantileHead` weights strictly on each fold's 4 training folds before predicting on the held-out fold.