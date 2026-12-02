"""
Track A: Threshold-Based Flood-Risk Classification Layer.

Provides catchment-specific flood threshold management, risk-ratio point
classification (NORMAL / ALERT / HIGH_RISK / UNKNOWN), and quantile-interval
decision rules on volumetric discharge forecasts (m3/s).

Note: Track A categories are proposed project risk categories for retrospective
threshold-based evaluation and must not be conflated with official CWC warning
levels or calibrated flood probabilities (Track B).
"""

from src.flood_risk.thresholds import (
    REQUIRED_THRESHOLD_COLUMNS,
    load_flood_thresholds,
    save_flood_thresholds,
    build_preperiod_statistical_thresholds,
    merge_official_cwc_thresholds,
)
from src.flood_risk.risk_classifier import (
    VALID_RISK_CATEGORIES,
    RiskBoundaries,
    compute_risk_ratio,
    classify_point_risk,
    classify_predictions_dataframe,
)
from src.flood_risk.uncertainty_rules import (
    classify_interval_risk,
    classify_interval_risk_series,
)

__all__ = [
    "REQUIRED_THRESHOLD_COLUMNS",
    "load_flood_thresholds",
    "save_flood_thresholds",
    "build_preperiod_statistical_thresholds",
    "merge_official_cwc_thresholds",
    "VALID_RISK_CATEGORIES",
    "RiskBoundaries",
    "compute_risk_ratio",
    "classify_point_risk",
    "classify_predictions_dataframe",
    "classify_interval_risk",
    "classify_interval_risk_series",
]
