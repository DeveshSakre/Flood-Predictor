"""
Unit tests for Track B: INDOFLOODS multi-criteria station matching,
leakage-safe daily flood label generation, and 5-fold hydrological independence.
"""

import numpy as np
import pandas as pd

from src.flood_classifier.dataset import match_indofloods_to_camels
from src.flood_classifier.label_generation import build_daily_flood_labels, summarize_label_counts
from src.flood_classifier.folds import assign_hydrological_oof_folds, verify_fold_independence
from src.flood_classifier.feature_builder import (
    APPROVED_STATIC_SUBSET,
    RegionalQ98Estimator,
    build_catchment_causal_features,
    get_classifier_feature_columns,
    assert_no_target_leakage,
)
from src.flood_classifier.classifier import SupervisedFloodClassifier
from src.flood_classifier.calibration import (
    ProbabilityCalibrator,
    apply_prior_shift,
    classify_experimental_flood_tiers,
    optimize_probability_threshold,
    evaluate_binary_flood_predictions,
    evaluate_event_level_detection,
)
from src.flood_classifier.inference import run_unified_flood_inference


def test_multi_criteria_station_matching_and_confidence():
    meta = pd.DataFrame([
        {
            "GaugeID": "INDO-1",
            "Warning Level": 100.0,
            "Danger Level": 102.0,
            "Station": "Hoshangabad",
            "Latitude": 22.75,
            "Longitude": 77.72,
            "River Name/ Tributory/ SubTributory": "Narmada",
            "Basin": "Narmada",
            "Start_date": pd.Timestamp("1980-01-01"),
            "End_date": pd.Timestamp("2020-05-01"),
            "Streamflow_Entries": 14000,
            "Privacy": "Open",
            "Source Catchment Area": 44548.0,
        },
        {
            "GaugeID": "INDO-2",
            "Warning Level": 50.0,
            "Danger Level": 52.0,
            "Station": "WrongStationName",
            "Latitude": 22.755,
            "Longitude": 77.725,
            "River Name/ Tributory/ SubTributory": "OtherRiver",
            "Basin": "Ganga",
            "Start_date": pd.Timestamp("1980-01-01"),
            "End_date": pd.Timestamp("2020-05-01"),
            "Streamflow_Entries": 1000,
            "Privacy": "Restricted",
            "Source Catchment Area": 5000.0,
        },
    ])
    events = pd.DataFrame([
        {"EventID": "INDO-1-1", "GaugeID": "INDO-1", "Start Date": pd.Timestamp("2003-08-10"), "End Date": pd.Timestamp("2003-08-12")},
    ])
    camels_groups = pd.DataFrame([
        {
            "gauge_id": "12026",
            "river_basin": "Narmada",
            "cwc_river": "Narmada",
            "cwc_site_name": "Hoshangabad",
            "cwc_area": 44548.0,
            "lat": 22.75,
            "lon": 77.72,
            "target_status": "HELD_OUT_GAUGED_TEST",
        },
    ])

    matched = match_indofloods_to_camels(meta, events, camels_groups, max_dist_km=5.0)
    r1 = matched[matched["indo_gauge_id"] == "INDO-1"].iloc[0]
    r2 = matched[matched["indo_gauge_id"] == "INDO-2"].iloc[0]

    assert r1["match_confidence"] == "HIGH"
    assert bool(r1["match_eligible_for_supervised"]) is True
    assert r1["camels_gauge_id"] == "12026"
    assert r2["match_confidence"] == "UNMATCHED"
    assert bool(r2["match_eligible_for_supervised"]) is False


def test_daily_label_generation_strict_coverage_gates():
    matched = pd.DataFrame([
        {
            "indo_gauge_id": "INDO-A",
            "camels_gauge_id": "03002",
            "camels_status": "SOURCE_GAUGED_TRAIN",
            "indo_start_date": "2000-01-03",
            "indo_end_date": "2000-01-12",
            "indo_streamflow_entries": 10,
            "n_events_total": 1,
            "match_confidence": "HIGH",
            "match_eligible_for_supervised": True,
        }
    ])
    # Event on 2000-01-06..2000-01-07
    events = pd.DataFrame([
        {
            "EventID": "INDO-A-1",
            "GaugeID": "INDO-A",
            "Start Date": pd.Timestamp("2000-01-06"),
            "End Date": pd.Timestamp("2000-01-07"),
            "Flood Type": "Severe Flood",
        }
    ])
    # Daily flow from 2000-01-01 to 2000-01-14:
    # Jan 1-2: outside INDOFLOODS window -> EXCLUDED
    # Jan 3-4: inside window, valid obs -> VALID_NON_FLOOD (0)
    # Jan 5:   buffer day (-1d) -> EXCLUDED_BOUNDARY_BUFFER (-1)
    # Jan 6-7: event -> VALID_FLOOD (1)
    # Jan 8:   buffer day (+1d) -> EXCLUDED_BOUNDARY_BUFFER (-1)
    # Jan 9:   inside window, missing obs -> EXCLUDED_MISSING_CAMELS_OBS (-1)
    # Jan 10-12: inside window, valid obs -> VALID_NON_FLOOD (0)
    # Jan 13-14: outside INDOFLOODS window -> EXCLUDED (-1)
    dates = pd.date_range("2000-01-01", "2000-01-14", freq="D")
    vals = [10.0] * len(dates)
    vals[8] = np.nan  # Jan 9 missing
    flow_df = pd.DataFrame({"date": dates, "3002": vals})

    labels = build_daily_flood_labels(
        matched_df=matched,
        events_df=events,
        camels_flow_df=flow_df,
        start_date="2000-01-01",
        end_date="2000-01-14",
        boundary_buffer_days=1,
    )
    assert len(labels) == 14
    by_date = labels.set_index("date")
    assert by_date.loc["2000-01-01", "y_flood"] == -1
    assert by_date.loc["2000-01-03", "y_flood"] == 0
    assert by_date.loc["2000-01-05", "y_flood"] == -1
    assert by_date.loc["2000-01-06", "y_flood"] == 1
    assert by_date.loc["2000-01-07", "y_flood"] == 1
    assert by_date.loc["2000-01-08", "y_flood"] == -1
    assert by_date.loc["2000-01-09", "y_flood"] == -1
    assert by_date.loc["2000-01-10", "y_flood"] == 0
    assert by_date.loc["2000-01-13", "y_flood"] == -1

    summary = summarize_label_counts(labels)
    assert int(summary.iloc[0]["flood_days"]) == 2
    assert int(summary.iloc[0]["non_flood_days"]) == 5
    assert int(summary.iloc[0]["excluded_days"]) == 7


def test_anomalous_long_duration_event_excluded():
    matched = pd.DataFrame([
        {
            "indo_gauge_id": "INDO-M",
            "camels_gauge_id": "05012",
            "camels_status": "HELD_OUT_GAUGED_VAL",
            "indo_start_date": "2000-01-01",
            "indo_end_date": "2000-12-31",
            "indo_streamflow_entries": 366,
            "n_events_total": 1,
            "match_confidence": "HIGH",
            "match_eligible_for_supervised": True,
        }
    ])
    # 100-day event exceeds max_event_duration_days=60 -> excluded (-1), not 1 or 0
    events = pd.DataFrame([
        {
            "EventID": "INDO-M-1",
            "GaugeID": "INDO-M",
            "Start Date": pd.Timestamp("2000-03-01"),
            "End Date": pd.Timestamp("2000-06-08"),
            "Flood Type": "Severe Flood",
        }
    ])
    dates = pd.date_range("2000-01-01", "2000-12-31", freq="D")
    flow_df = pd.DataFrame({"date": dates, "5012": [50.0] * len(dates)})
    labels = build_daily_flood_labels(
        matched, events, flow_df, start_date="2000-01-01", end_date="2000-12-31", max_event_duration_days=60
    )
    by_date = labels.set_index("date")
    assert by_date.loc["2000-04-15", "y_flood"] == -1
    assert by_date.loc["2000-04-15", "label_status"] == "EXCLUDED_ANOMALOUS_DURATION"
    assert by_date.loc["2000-01-15", "y_flood"] == 0


def test_oof_fold_hydrological_independence_on_processed_splits():
    train_meta = pd.read_csv("data/processed/candidate_source_catchments.csv", dtype={"gauge_id": str})
    id_map = pd.read_csv("data/processed/id_mapping.csv", dtype={"standard_gauge_id": str})
    edges_train = pd.read_csv("data/processed/graph/edges_train.csv")

    # Minimal mock matched table covering a few train basins
    matched = pd.DataFrame([
        {"camels_gauge_id": "03002", "n_events_1980_2020": 50, "match_eligible_for_supervised": True},
        {"camels_gauge_id": "04001", "n_events_1980_2020": 40, "match_eligible_for_supervised": True},
        {"camels_gauge_id": "15001", "n_events_1980_2020": 30, "match_eligible_for_supervised": True},
    ])

    folds = assign_hydrological_oof_folds(train_meta, matched, id_map, n_folds=5)
    audit = verify_fold_independence(folds, edges_train, proximity_km=10.0)
    assert audit["all_checks_passed"] is True
    assert audit["cross_fold_edges_count"] == 0
    assert audit["close_cross_fold_pairs_count"] == 0
    assert len(audit["shared_river_basins"]) == 0
    assert len(audit["shared_connectivity_groups"]) == 0
    assert len(audit["shared_main_bas"]) == 0


def test_causal_feature_builder_and_anti_leakage():
    import pytest
    with pytest.raises(AssertionError):
        assert_no_target_leakage(["q50", "y_true"])
    with pytest.raises(AssertionError):
        assert_no_target_leakage(["q50", "q_mean"])

    dates = pd.date_range("2000-01-01", "2000-01-20", freq="D")
    preds = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "q10": np.linspace(5.0, 20.0, len(dates)),
        "q50": np.linspace(10.0, 50.0, len(dates)),
        "q90": np.linspace(20.0, 90.0, len(dates)),
    })
    forcing = pd.DataFrame({
        "year": dates.year,
        "month": dates.month,
        "day": dates.day,
        "prcp(mm/day)": np.arange(len(dates), dtype=float),
        "tmax(C)": 30.0,
        "tmin(C)": 20.0,
        "rel_hum(%)": 60.0,
        "pet_gleam(mm/day)": 4.0,
        "sm_lvl1(kg/m2)": 15.0,
        "sm_lvl2(kg/m2)": 60.0,
        "sm_lvl3(kg/m2)": 150.0,
        "sm_lvl4(kg/m2)": 400.0,
    })
    static_row = pd.Series({c: 10.0 for c in APPROVED_STATIC_SUBSET})
    static_row["ghi_area"] = 1000.0

    feats = build_catchment_causal_features(preds, forcing, static_row, regional_q98_est=100.0)
    feat_cols = get_classifier_feature_columns(include_regional_ratio=True)
    for col in feat_cols:
        assert col in feats.columns
    assert "y_true" not in feats.columns
    assert np.allclose(feats["interval_width"], feats["q90"] - feats["q10"])


def test_classifier_calibration_and_unified_inference():
    rng = np.random.default_rng(42)
    feat_cols = get_classifier_feature_columns(include_regional_ratio=True)
    n_tr, n_val = 200, 100
    X_tr = pd.DataFrame(rng.normal(size=(n_tr, len(feat_cols))), columns=feat_cols)
    y_tr = (X_tr["q50"] > 1.2).astype(int).to_numpy()
    if y_tr.sum() < 5:
        y_tr[:15] = 1

    X_val = pd.DataFrame(rng.normal(size=(n_val, len(feat_cols))), columns=feat_cols)
    y_val = (X_val["q50"] > 1.2).astype(int).to_numpy()
    if y_val.sum() < 5:
        y_val[:10] = 1

    for m_type in ["random_forest", "xgboost"]:
        clf = SupervisedFloodClassifier(model_type=m_type, feature_cols=feat_cols, params={"n_estimators": 20})
        clf.fit(X_tr, y_tr)
        p_val = clf.predict_proba(X_val)
        assert p_val.shape == (n_val,)
        assert np.all((p_val >= 0.0) & (p_val <= 1.0))

    cal = ProbabilityCalibrator("platt").fit(p_val, y_val)
    p_cal = cal.transform(p_val)
    assert np.all((p_cal >= 0.0) & (p_cal <= 1.0))

    th = optimize_probability_threshold(y_val, p_cal, beta=1.5)
    assert 0.05 <= th["best_threshold"] <= 0.95
    ev = evaluate_binary_flood_predictions(y_val, p_cal, th["best_threshold"], n_bootstrap=20)
    assert "brier_score" in ev and "pr_auc" in ev

    X_val["catchment_id"] = "12026"
    X_val["date"] = pd.date_range("2003-01-01", periods=n_val, freq="D").strftime("%Y-%m-%d")
    X_val["q10"] = np.maximum(X_val["q10"], 0.0)
    X_val["q50"] = np.maximum(X_val["q50"], X_val["q10"])
    X_val["q90"] = np.maximum(X_val["q90"], X_val["q50"])
    out = run_unified_flood_inference(X_val, clf, cal, th["best_threshold"])
    assert set(out["flood_prediction"].unique()).issubset({"YES", "NO"})
    for col in ["catchment_id", "date", "predicted_discharge", "q10", "q50", "q90", "flood_probability", "flood_prediction", "risk_category", "threshold_source"]:
        assert col in out.columns

    df_ev = pd.DataFrame({
        "catchment_id": ["12026"] * 6,
        "date": pd.date_range("2003-08-01", periods=6, freq="D").strftime("%Y-%m-%d"),
        "y_flood": [0, 1, 1, 0, 0, 1],
        "flood_probability": [0.1, 0.8, 0.4, 0.1, 0.1, 0.2],
        "flood_binary_pred": [0, 1, 0, 0, 0, 0],
    })
    ev_det = evaluate_event_level_detection(df_ev, tolerance_days=1)
    assert ev_det["events_total"] == 2
    assert ev_det["events_detected"] == 1


def test_strict_lag1_zero_same_day_leakage():
    dates = pd.date_range("2000-01-01", "2000-01-20", freq="D")
    preds = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "q10": np.linspace(5.0, 20.0, len(dates)),
        "q50": np.linspace(10.0, 50.0, len(dates)),
        "q90": np.linspace(20.0, 90.0, len(dates)),
    })
    forcing = pd.DataFrame({
        "year": dates.year,
        "month": dates.month,
        "day": dates.day,
        "prcp(mm/day)": np.arange(len(dates), dtype=float),
        "tmax(C)": 30.0 + np.arange(len(dates), dtype=float),
        "tmin(C)": 20.0,
        "rel_hum(%)": 60.0,
        "pet_gleam(mm/day)": 4.0,
        "sm_lvl1(kg/m2)": 15.0,
        "sm_lvl2(kg/m2)": 60.0,
        "sm_lvl3(kg/m2)": 150.0,
        "sm_lvl4(kg/m2)": 400.0,
    })
    static_row = pd.Series({c: 10.0 for c in APPROVED_STATIC_SUBSET})
    static_row["ghi_area"] = 1000.0

    feats_t1 = build_catchment_causal_features(preds, forcing, static_row, regional_q98_est=100.0, forcing_lag_days=1)
    lag1_cols = get_classifier_feature_columns(include_regional_ratio=True, forcing_lag_days=1)
    assert len(lag1_cols) == 47
    for c in lag1_cols:
        assert c in feats_t1.columns

    # Mutate day-10 (2000-01-10) and future weather: strict t-1 row for 2000-01-10 must be unaffected
    forcing_mut = forcing.copy()
    forcing_mut.loc[9:, "prcp(mm/day)"] = 9999.0
    feats_t1_mut = build_catchment_causal_features(preds, forcing_mut, static_row, regional_q98_est=100.0, forcing_lag_days=1)
    row_orig = feats_t1.loc[feats_t1["date"] == "2000-01-10", lag1_cols].iloc[0]
    row_mut = feats_t1_mut.loc[feats_t1_mut["date"] == "2000-01-10", lag1_cols].iloc[0]
    assert np.allclose(row_orig.to_numpy(dtype=float), row_mut.to_numpy(dtype=float))
    # Verify exact t-1 alignment: 2000-01-10 sees prcp from 2000-01-09 (=8.0) and roll_3d = 6+7+8 = 21.0
    assert row_orig["prcp_lag1"] == 8.0
    assert row_orig["prcp_roll_3d_sum_lag1"] == 21.0


def test_prior_shift_and_experimental_tiers():
    p = np.array([0.05, 0.25, 0.50, 0.80, 0.95])
    assert np.allclose(apply_prior_shift(p, source_prior=0.026, target_prior=0.026), p)
    p_low = apply_prior_shift(p, source_prior=0.026, target_prior=0.0032)
    assert np.all((p_low >= 0.0) & (p_low <= 1.0))
    assert np.all(p_low < p)
    assert np.all(np.diff(p_low) > 0)

    tiers = classify_experimental_flood_tiers(np.array([0.10, 0.30, 0.55, 0.85]), alert_threshold=0.30, high_risk_threshold=0.70)
    assert list(tiers) == ["NORMAL", "ALERT", "ALERT", "HIGH_RISK"]
