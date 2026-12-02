"""
Unified inference pipeline combining discharge forecasts (q10, q50, q90),
Track B calibrated ML flood probabilities + YES/NO predictions, and optional
Track A risk categories into the standardized final output schema.
"""

from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd

from src.flood_classifier.classifier import SupervisedFloodClassifier
from src.flood_classifier.calibration import ProbabilityCalibrator
from src.flood_risk.risk_classifier import RiskBoundaries, classify_predictions_dataframe


def run_unified_flood_inference(
    features_df: pd.DataFrame,
    classifier: SupervisedFloodClassifier,
    calibrator: ProbabilityCalibrator,
    decision_threshold: float,
    thresholds_df: Optional[pd.DataFrame] = None,
    boundaries: Optional[RiskBoundaries] = None,
) -> pd.DataFrame:
    """
    Generate unified daily flood predictions with columns:
        catchment_id, date, predicted_discharge, q10, q50, q90,
        flood_probability, flood_prediction, risk_category, threshold_source
    """
    raw_probs = classifier.predict_proba(features_df)
    cal_probs = calibrator.transform(raw_probs)
    binary_pred = (cal_probs >= decision_threshold).astype(int)
    yes_no = np.where(binary_pred == 1, "YES", "NO")

    out = pd.DataFrame(
        {
            "catchment_id": features_df["catchment_id"].astype(str).str.zfill(5),
            "date": features_df["date"].astype(str),
            "predicted_discharge": features_df["q50"].to_numpy(dtype=np.float64),
            "q10": features_df["q10"].to_numpy(dtype=np.float64),
            "q50": features_df["q50"].to_numpy(dtype=np.float64),
            "q90": features_df["q90"].to_numpy(dtype=np.float64),
            "flood_probability": cal_probs,
            "flood_prediction": yes_no,
            "flood_binary_pred": binary_pred,
        }
    )

    if thresholds_df is not None:
        risk_out = classify_predictions_dataframe(
            predictions_df=out.rename(columns={"catchment_id": "gauge_id"}),
            thresholds_df=thresholds_df,
            boundaries=boundaries,
            id_col="gauge_id",
            date_col="date",
            discharge_col="q50",
            lower_col="q10",
            upper_col="q90",
        )
        out = out.merge(
            risk_out[["catchment_id", "date", "risk_category", "threshold_source"]],
            on=["catchment_id", "date"],
            how="left",
        )
    else:
        out["risk_category"] = "UNKNOWN"
        out["threshold_source"] = "NONE"

    cols = [
        "catchment_id",
        "date",
        "predicted_discharge",
        "q10",
        "q50",
        "q90",
        "flood_probability",
        "flood_prediction",
        "risk_category",
        "threshold_source",
        "flood_binary_pred",
    ]
    return out[cols].sort_values(["catchment_id", "date"]).reset_index(drop=True)
