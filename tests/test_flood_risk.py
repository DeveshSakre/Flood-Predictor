"""
Unit tests for Track A: Threshold-based flood-risk classification and uncertainty rules.
"""

import numpy as np
import pandas as pd
import pytest

from src.flood_risk.thresholds import (
    REQUIRED_THRESHOLD_COLUMNS,
    validate_thresholds_dataframe,
    build_preperiod_statistical_thresholds,
    merge_official_cwc_thresholds,
)
from src.flood_risk.risk_classifier import (
    RiskBoundaries,
    compute_risk_ratio,
    classify_point_risk,
    classify_predictions_dataframe,
)
from src.flood_risk.uncertainty_rules import classify_interval_risk


def test_risk_boundaries_validation():
    b = RiskBoundaries(alert_ratio=0.70, high_risk_ratio=1.00)
    assert b.alert_ratio == 0.70
    assert b.high_risk_ratio == 1.00

    with pytest.raises(ValueError):
        RiskBoundaries(alert_ratio=1.0, high_risk_ratio=0.8)
    with pytest.raises(ValueError):
        RiskBoundaries(alert_ratio=-0.1, high_risk_ratio=1.0)


def test_point_risk_boundary_transitions():
    thresh = 100.0
    assert classify_point_risk(0.0, thresh) == "NORMAL"
    assert classify_point_risk(69.99, thresh) == "NORMAL"
    assert classify_point_risk(70.0, thresh) == "ALERT"
    assert classify_point_risk(99.99, thresh) == "ALERT"
    assert classify_point_risk(100.0, thresh) == "HIGH_RISK"
    assert classify_point_risk(250.0, thresh) == "HIGH_RISK"


def test_point_risk_unknown_handling():
    assert classify_point_risk(np.nan, 100.0) == "UNKNOWN"
    assert classify_point_risk(-5.0, 100.0) == "UNKNOWN"
    assert classify_point_risk(50.0, np.nan) == "UNKNOWN"
    assert classify_point_risk(50.0, 0.0) == "UNKNOWN"
    assert classify_point_risk(50.0, -10.0) == "UNKNOWN"
    assert np.isnan(compute_risk_ratio(50.0, 0.0))


def test_uncertainty_interval_rules():
    thresh = 100.0
    assert classify_interval_risk(20.0, 80.0, thresh) == "NORMAL"
    assert classify_interval_risk(50.0, 100.0, thresh) == "ALERT"
    assert classify_interval_risk(50.0, 150.0, thresh) == "ALERT"
    assert classify_interval_risk(100.0, 200.0, thresh) == "HIGH_RISK"
    assert classify_interval_risk(120.0, 200.0, thresh) == "HIGH_RISK"
    # Invalid / crossing / missing -> UNKNOWN
    assert classify_interval_risk(120.0, 90.0, thresh) == "UNKNOWN"
    assert classify_interval_risk(np.nan, 120.0, thresh) == "UNKNOWN"
    assert classify_interval_risk(10.0, 50.0, np.nan) == "UNKNOWN"


def test_preperiod_threshold_cutoff_and_unknown():
    dates = pd.date_range("1998-01-01", "2000-12-31", freq="D")
    rows = []
    for d in dates:
        # 08001 has valid pre-1999 data (~638 days) with values 1..638 before cutoff,
        # and huge spike 10000 after cutoff (must NOT leak into pre-1999 Q98!)
        val_a = 10000.0 if d >= pd.Timestamp("1999-10-01") else 100.0
        rows.append({"date": d, "gauge_id": "8001", "y_true": val_a})
        # 08002 has only 100 days pre-1999 (< 365 min_valid_days) -> UNKNOWN
        val_b = 50.0 if d >= pd.Timestamp("1999-06-23") else np.nan
        rows.append({"date": d, "gauge_id": "8002", "y_true": val_b})

    obs_df = pd.DataFrame(rows)
    th = build_preperiod_statistical_thresholds(
        obs_df, ["08001", "08002"], quantile=0.98, cutoff_date="1999-10-01", min_valid_days=365
    )
    assert list(th.columns) == REQUIRED_THRESHOLD_COLUMNS
    row_a = th[th["catchment_id"] == "08001"].iloc[0]
    row_b = th[th["catchment_id"] == "08002"].iloc[0]
    assert np.isclose(row_a["threshold_value"], 100.0)
    assert pd.isna(row_b["threshold_value"])
    assert row_b["confidence_or_quality"] == "UNAVAILABLE"


def test_classify_predictions_dataframe_schema():
    preds = pd.DataFrame({
        "date": ["2003-08-01", "2003-08-02", "2003-08-01"],
        "gauge_id": ["8001", "8001", "8002"],
        "q10": [20.0, 90.0, 10.0],
        "q50": [50.0, 120.0, 40.0],
        "q90": [80.0, 200.0, 90.0],
    })
    th = validate_thresholds_dataframe(pd.DataFrame([
        {
            "catchment_id": "08001",
            "threshold_value": 100.0,
            "threshold_unit": "m3/s",
            "threshold_source": "test_proxy",
            "threshold_method": "q98",
            "confidence_or_quality": "PROXY_HIGH_COVERAGE",
            "notes": "ok",
        },
        {
            "catchment_id": "08002",
            "threshold_value": np.nan,
            "threshold_unit": "m3/s",
            "threshold_source": "UNAVAILABLE",
            "threshold_method": "q98",
            "confidence_or_quality": "UNAVAILABLE",
            "notes": "missing",
        },
    ]))

    out = classify_predictions_dataframe(preds, th)
    assert list(out["risk_category"]) == ["NORMAL", "HIGH_RISK", "UNKNOWN"]
    assert list(out["uncertainty_risk_category"]) == ["NORMAL", "ALERT", "UNKNOWN"]
    assert out["catchment_id"].tolist() == ["08001", "08001", "08002"]


def test_merge_official_cwc_thresholds():
    base = pd.DataFrame([{
        "catchment_id": "08001",
        "threshold_value": 100.0,
        "threshold_unit": "m3/s",
        "threshold_source": "proxy",
        "threshold_method": "q98",
        "confidence_or_quality": "PROXY",
        "notes": "",
    }])
    official = pd.DataFrame([{
        "catchment_id": "08001",
        "threshold_value": 250.0,
        "threshold_unit": "m3/s",
        "threshold_source": "CWC Official",
        "threshold_method": "rating_curve",
        "confidence_or_quality": "OFFICIAL",
        "notes": "verified",
    }])
    merged = merge_official_cwc_thresholds(base, official)
    assert merged.iloc[0]["threshold_value"] == 250.0
    assert merged.iloc[0]["threshold_source"] == "CWC Official"
