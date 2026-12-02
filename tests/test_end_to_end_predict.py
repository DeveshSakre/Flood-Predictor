"""
Phase 10 & 11 Integration and Causality Tests for `src.predict`.

Covers:
- End-to-end inference on held-out unseen Narmada test catchment & operational ungauged demo catchment
- Quantile non-crossing and non-negativity
- Strict t-1 causal isolation (day-t weather corruption/removal causes zero change)
- Missing history (<64 days), NaN lookback forcing, invalid catchment/date -> explicit UNKNOWN status
- CLI JSON entrypoint schema validation
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from src.data.loaders import load_catchment_forcing
from src.predict import EndToEndFloodPredictor, main as predict_cli_main


@pytest.fixture(scope="module")
def predictor() -> EndToEndFloodPredictor:
    return EndToEndFloodPredictor()


def test_end_to_end_held_out_test_catchment(predictor: EndToEndFloodPredictor):
    res = predictor.predict("12026", "2005-08-18")
    assert res["status"] == "OK"
    assert res["partition"] == "TEST"
    assert res["catchment_id"] == "12026"
    assert res["date"] == "2005-08-18"
    assert res["q10_m3s"] >= 0.0
    assert res["q10_m3s"] <= res["q50_m3s"] <= res["q90_m3s"]
    assert res["predicted_discharge_m3s"] == res["q50_m3s"]
    assert 0.0 <= res["raw_classifier_score"] <= 1.0
    assert 0.0 <= res["experimental_risk_score"] <= 1.0
    assert res["flood_prediction"] in {"YES", "NO"}
    assert res["risk_category"] in {"NORMAL", "ALERT", "HIGH_RISK"}
    assert "STRICT_T_MINUS_1" in res["causality_mode"]
    assert "NOT an official" in res["risk_category_note"]


def test_end_to_end_ungauged_demo_catchment(predictor: EndToEndFloodPredictor):
    res = predictor.predict("05020", "2005-08-18")
    assert res["status"] == "OK"
    assert res["partition"] == "UNGAUGED_DEMO"
    assert res["q10_m3s"] <= res["q50_m3s"] <= res["q90_m3s"]
    assert res["risk_category"] in {"NORMAL", "ALERT", "HIGH_RISK"}
    assert res["flood_prediction"] in {"YES", "NO"}


def test_strict_t_minus_1_causal_invariance(predictor: EndToEndFloodPredictor):
    """
    Corrupting or dropping day-t and future (>t) weather MUST produce
    bit-for-bit identical predictions, proving zero same-day weather leakage.
    """
    raw_df = load_catchment_forcing("12026")
    dt = pd.to_datetime(raw_df[["year", "month", "day"]])

    # Scenario A: true unmodified historical series
    res_clean = predictor.predict("12026", "2005-08-18", forcing_df_override=raw_df)

    # Scenario B: overwrite day-t (2005-08-18) and future days with extreme fake storm
    corrupted = raw_df.copy()
    mask_t_or_future = dt >= pd.Timestamp("2005-08-18")
    corrupted.loc[mask_t_or_future, "prcp(mm/day)"] = 99999.0
    corrupted.loc[mask_t_or_future, "sm_lvl1(kg/m2)"] = 99999.0
    corrupted.loc[mask_t_or_future, "tmax(C)"] = 55.0
    res_corrupted = predictor.predict("12026", "2005-08-18", forcing_df_override=corrupted)

    # Scenario C: truncate series strictly to < 2005-08-18 (simulate real-time prior evening issuance)
    truncated = raw_df[dt < pd.Timestamp("2005-08-18")].copy()
    res_truncated = predictor.predict("12026", "2005-08-18", forcing_df_override=truncated)

    for res_alt in (res_corrupted, res_truncated):
        assert res_alt["status"] == "OK"
        assert res_alt["q10_m3s"] == res_clean["q10_m3s"]
        assert res_alt["q50_m3s"] == res_clean["q50_m3s"]
        assert res_alt["q90_m3s"] == res_clean["q90_m3s"]
        assert res_alt["raw_classifier_score"] == res_clean["raw_classifier_score"]
        assert res_alt["experimental_risk_score"] == res_clean["experimental_risk_score"]
        assert res_alt["risk_category"] == res_clean["risk_category"]
        assert res_alt["flood_prediction"] == res_clean["flood_prediction"]


def test_unknown_on_insufficient_history_and_bad_inputs(predictor: EndToEndFloodPredictor):
    # Insufficient 64-day lookback history
    early = predictor.predict("12026", "1980-01-05")
    assert early["status"] == "UNKNOWN / INSUFFICIENT DATA"
    assert early["risk_category"] == "UNKNOWN"
    assert early["flood_prediction"] == "UNKNOWN"
    assert early["q50_m3s"] is None

    # Unknown catchment ID
    bad_gid = predictor.predict("99999", "2005-08-18")
    assert bad_gid["status"] == "UNKNOWN / INSUFFICIENT DATA"
    assert bad_gid["risk_category"] == "UNKNOWN"
    assert bad_gid["flood_prediction"] == "UNKNOWN"

    # Invalid date string
    bad_date = predictor.predict("12026", "invalid-date")
    assert bad_date["status"] == "UNKNOWN / INSUFFICIENT DATA"
    assert bad_date["risk_category"] == "UNKNOWN"

    # NaN injected inside the t-64..t-1 lookback window
    raw_df = load_catchment_forcing("12026")
    dt = pd.to_datetime(raw_df[["year", "month", "day"]])
    nan_df = raw_df.copy()
    nan_df.loc[dt == pd.Timestamp("2005-08-10"), "prcp(mm/day)"] = np.nan
    nan_res = predictor.predict("12026", "2005-08-18", forcing_df_override=nan_df)
    assert nan_res["status"] == "UNKNOWN / INSUFFICIENT DATA"
    assert nan_res["risk_category"] == "UNKNOWN"
    assert nan_res["flood_prediction"] == "UNKNOWN"


def test_cli_json_entrypoint(capsys):
    rc = predict_cli_main(["--catchment_id", "12004", "--date", "2006-08-05", "--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    for key in [
        "catchment_id",
        "date",
        "status",
        "predicted_discharge_m3s",
        "q10_m3s",
        "q50_m3s",
        "q90_m3s",
        "raw_classifier_score",
        "experimental_risk_score",
        "flood_prediction",
        "risk_category",
    ]:
        assert key in payload
