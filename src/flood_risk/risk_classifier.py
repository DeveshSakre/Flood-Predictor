"""
Threshold-based point flood-risk classification (Track A).

Computes risk_ratio = predicted_discharge / flood_threshold and maps it to
configurable project risk categories:
    - NORMAL:    risk_ratio < alert_ratio (default 0.70)
    - ALERT:     alert_ratio <= risk_ratio < high_risk_ratio (default 1.00)
    - HIGH_RISK: risk_ratio >= high_risk_ratio
    - UNKNOWN:   missing, negative, or non-finite prediction or threshold

These boundaries are proposed starting rules for retrospective evaluation, not
official CWC operational warning standards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

from src.flood_risk.thresholds import normalize_catchment_id, validate_thresholds_dataframe
from src.flood_risk.uncertainty_rules import classify_interval_risk_series

VALID_RISK_CATEGORIES = ("NORMAL", "ALERT", "HIGH_RISK", "UNKNOWN")


@dataclass(frozen=True)
class RiskBoundaries:
    """Configurable risk-ratio thresholds separating NORMAL, ALERT, and HIGH_RISK."""

    alert_ratio: float = 0.70
    high_risk_ratio: float = 1.00

    def __post_init__(self) -> None:
        if not (np.isfinite(self.alert_ratio) and np.isfinite(self.high_risk_ratio)):
            raise ValueError("Risk boundary ratios must be finite numbers.")
        if not (0.0 < self.alert_ratio < self.high_risk_ratio):
            raise ValueError(
                f"Expected 0 < alert_ratio < high_risk_ratio, "
                f"got alert_ratio={self.alert_ratio}, high_risk_ratio={self.high_risk_ratio}"
            )


def compute_risk_ratio(
    predicted_discharge: float,
    flood_threshold: float,
) -> float:
    """
    Compute predicted_discharge / flood_threshold.
    Returns np.nan if prediction is invalid/negative or threshold is missing/non-positive.
    """
    try:
        pred = float(predicted_discharge)
        thresh = float(flood_threshold)
    except (TypeError, ValueError):
        return float("nan")

    if not (np.isfinite(pred) and np.isfinite(thresh)):
        return float("nan")
    if pred < 0.0 or thresh <= 0.0:
        return float("nan")
    return pred / thresh


def classify_point_risk(
    predicted_discharge: float,
    flood_threshold: float,
    boundaries: Optional[RiskBoundaries] = None,
) -> str:
    """Classify a single discharge forecast against a catchment threshold."""
    bounds = boundaries or RiskBoundaries()
    ratio = compute_risk_ratio(predicted_discharge, flood_threshold)
    if not np.isfinite(ratio):
        return "UNKNOWN"
    if ratio < bounds.alert_ratio:
        return "NORMAL"
    if ratio < bounds.high_risk_ratio:
        return "ALERT"
    return "HIGH_RISK"


def classify_predictions_dataframe(
    predictions_df: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    boundaries: Optional[RiskBoundaries] = None,
    id_col: str = "gauge_id",
    date_col: str = "date",
    discharge_col: str = "q50",
    lower_col: Optional[str] = "q10",
    upper_col: Optional[str] = "q90",
) -> pd.DataFrame:
    """
    Vectorized Track A flood-risk classification over a daily prediction table.

    Produces standardized columns:
        catchment_id, date, predicted_discharge, flood_threshold, risk_ratio,
        risk_category, threshold_source, uncertainty_lower, uncertainty_upper,
        uncertainty_risk_category (when lower/upper bounds are present).
    """
    bounds = boundaries or RiskBoundaries()
    thresh = validate_thresholds_dataframe(thresholds_df)

    if id_col not in predictions_df.columns:
        raise ValueError(f"Missing id column '{id_col}' in predictions_df")
    if date_col not in predictions_df.columns:
        raise ValueError(f"Missing date column '{date_col}' in predictions_df")
    if discharge_col not in predictions_df.columns:
        raise ValueError(f"Missing discharge column '{discharge_col}' in predictions_df")

    work = predictions_df.copy()
    work["catchment_id"] = work[id_col].map(normalize_catchment_id)
    work["date"] = pd.to_datetime(work[date_col]).dt.strftime("%Y-%m-%d")
    work["predicted_discharge"] = pd.to_numeric(work[discharge_col], errors="coerce")

    merged = work.merge(
        thresh[["catchment_id", "threshold_value", "threshold_source"]],
        on="catchment_id",
        how="left",
    )
    merged["flood_threshold"] = pd.to_numeric(merged["threshold_value"], errors="coerce")
    merged["threshold_source"] = merged["threshold_source"].fillna("MISSING_THRESHOLD")

    pred_vals = merged["predicted_discharge"].to_numpy(dtype=np.float64)
    thresh_vals = merged["flood_threshold"].to_numpy(dtype=np.float64)

    valid_mask = (
        np.isfinite(pred_vals)
        & (pred_vals >= 0.0)
        & np.isfinite(thresh_vals)
        & (thresh_vals > 0.0)
    )

    risk_ratio = np.full(len(merged), np.nan, dtype=np.float64)
    risk_ratio[valid_mask] = pred_vals[valid_mask] / thresh_vals[valid_mask]

    categories = np.full(len(merged), "UNKNOWN", dtype=object)
    normal_mask = valid_mask & (risk_ratio < bounds.alert_ratio)
    alert_mask = valid_mask & (risk_ratio >= bounds.alert_ratio) & (risk_ratio < bounds.high_risk_ratio)
    high_mask = valid_mask & (risk_ratio >= bounds.high_risk_ratio)

    categories[normal_mask] = "NORMAL"
    categories[alert_mask] = "ALERT"
    categories[high_mask] = "HIGH_RISK"

    out = pd.DataFrame(
        {
            "catchment_id": merged["catchment_id"],
            "date": merged["date"],
            "predicted_discharge": pred_vals,
            "flood_threshold": thresh_vals,
            "risk_ratio": risk_ratio,
            "risk_category": categories,
            "threshold_source": merged["threshold_source"],
        }
    )

    has_bounds = (
        lower_col is not None
        and upper_col is not None
        and lower_col in predictions_df.columns
        and upper_col in predictions_df.columns
    )
    if has_bounds:
        low_vals = pd.to_numeric(merged[lower_col], errors="coerce").to_numpy(dtype=np.float64)
        high_vals = pd.to_numeric(merged[upper_col], errors="coerce").to_numpy(dtype=np.float64)
        out["uncertainty_lower"] = low_vals
        out["uncertainty_upper"] = high_vals
        out["uncertainty_risk_category"] = classify_interval_risk_series(
            low_vals, high_vals, thresh_vals
        )

    return out.sort_values(["catchment_id", "date"]).reset_index(drop=True)
