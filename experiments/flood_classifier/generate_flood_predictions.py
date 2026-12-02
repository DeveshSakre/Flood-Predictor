"""
Stage 9: Generate Integrated Daily Flood Predictions (Discharge + Calibrated
Flood Probability + YES/NO + Optional Track A Risk Category).

Generates outputs for:
1. Held-Out Test Catchments (37 basins over 1999-2009 from Option B predictions;
   and 3 matched Narmada basins over full 1980-2020).
2. 5 Operational Ungauged Demo Catchments (05020, 15029, 17004, 17010, 17020):
   forward prediction demonstrations only—zero ground-truth labels or accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loaders import load_catchment_forcing
from src.flood_risk.thresholds import load_flood_thresholds, normalize_catchment_id
from src.flood_risk.risk_classifier import RiskBoundaries
from src.flood_classifier.feature_builder import (
    load_raw_approved_static_subset,
    build_catchment_causal_features,
)
from src.flood_classifier.inference import run_unified_flood_inference


def _build_features_for_forecast_df(
    fc_df: pd.DataFrame,
    static_raw_df: pd.DataFrame,
    reg_q98,
) -> pd.DataFrame:
    work = fc_df.copy()
    work["catchment_id"] = work["gauge_id"].map(normalize_catchment_id)
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")
    reg_series = reg_q98.predict(static_raw_df)

    parts = []
    for cid, grp in work.groupby("catchment_id"):
        forcing_df = load_catchment_forcing(cid)
        q98_est = float(reg_series.loc[cid]) if cid in reg_series.index else None
        df_c = build_catchment_causal_features(grp, forcing_df, static_raw_df.loc[cid], regional_q98_est=q98_est)
        df_c["catchment_id"] = cid
        parts.append(df_c)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    print("=" * 85)
    print("STAGE 9: INTEGRATED FLOOD PREDICTION GENERATION (TEST + 5 UNGAUGED DEMO)")
    print("=" * 85)

    res_dir = REPO_ROOT / "results" / "flood_classifier"
    cache_dir = res_dir / "cache"
    model_dir = REPO_ROOT / "models" / "flood_classifier"

    bundle = joblib.load(model_dir / "best_classifier_bundle.joblib")
    clf = bundle["classifier"]
    cal = bundle["calibrator"]
    thresh = float(bundle["decision_threshold"])
    reg_q98 = bundle["regional_q98_estimator"]

    static_raw_df = load_raw_approved_static_subset(
        REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "attributes_csv"
    )
    track_a_thresh = load_flood_thresholds(REPO_ROOT / "data" / "processed" / "flood_thresholds.csv")
    boundaries = RiskBoundaries(0.70, 1.00)

    # 1. All 37 Held-Out Test Catchments (1999-10-01 to 2009-09-30)
    opt_b_test = pd.read_csv(REPO_ROOT / "results" / "quantile" / "quantile_test_predictions.csv.gz")
    test_feats = _build_features_for_forecast_df(opt_b_test, static_raw_df, reg_q98)
    test_unified = run_unified_flood_inference(
        features_df=test_feats,
        classifier=clf,
        calibrator=cal,
        decision_threshold=thresh,
        thresholds_df=track_a_thresh,
        boundaries=boundaries,
    ).drop(columns=["flood_binary_pred"])
    test_unified.to_csv(res_dir / "test_flood_predictions_1999_2009.csv.gz", index=False, compression="gzip")
    print(f"Saved 37-basin test unified predictions (1999-2009): {len(test_unified):,} rows | "
          f"YES={int((test_unified['flood_prediction']=='YES').sum()):,}")

    # 2. 5 Operational Ungauged Demo Catchments (Forward predictions ONLY; NO ground-truth labels)
    demo_fc = pd.read_csv(cache_dir / "demo_forecasts_1980_2020.csv.gz", dtype={"gauge_id": str})
    demo_feats = _build_features_for_forecast_df(demo_fc, static_raw_df, reg_q98)
    demo_unified = run_unified_flood_inference(
        features_df=demo_feats,
        classifier=clf,
        calibrator=cal,
        decision_threshold=thresh,
        thresholds_df=None,
    ).drop(columns=["flood_binary_pred"])
    demo_unified.to_csv(res_dir / "demo_ungauged_flood_predictions.csv.gz", index=False, compression="gzip")

    demo_summary = (
        demo_unified.groupby("catchment_id")
        .agg(
            total_days=("date", "count"),
            predicted_flood_days=("flood_prediction", lambda s: int((s == "YES").sum())),
            max_flood_probability=("flood_probability", "max"),
            mean_flood_probability=("flood_probability", "mean"),
            max_q50_m3s=("q50", "max"),
        )
        .reset_index()
    )
    demo_summary.to_csv(res_dir / "demo_ungauged_summary.csv", index=False)
    print("\n5 Operational Ungauged Demo Catchments (Qualitative Forward Predictions Only — No Ground Truth):")
    print(demo_summary.to_string(index=False))

    demo_note = {
        "note": (
            "Operational ungauged demonstration outputs only. These 5 catchments have 0% "
            "observed streamflow and no INDOFLOODS labels; accuracy and classification metrics "
            "cannot be computed without independent ground truth."
        ),
        "model_used": bundle["best_model_type"],
        "decision_threshold": thresh,
        "summary": demo_summary.to_dict(orient="records"),
    }
    with open(res_dir / "demo_ungauged_summary.json", "w", encoding="utf-8") as f:
        json.dump(demo_note, f, indent=2)


if __name__ == "__main__":
    main()
