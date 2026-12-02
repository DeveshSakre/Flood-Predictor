"""
Quantile-interval flood-risk decision rules (Track A uncertainty extension).

Uses validated [Q10, Q90] volumetric discharge bounds from Option B QuantileHead:
    - NORMAL:    uncertainty_upper < flood_threshold
    - ALERT:     uncertainty_lower < flood_threshold <= uncertainty_upper
    - HIGH_RISK: uncertainty_lower >= flood_threshold
    - UNKNOWN:   missing/non-finite bounds, crossing (lower > upper), or invalid threshold

Note: Q10 and Q90 are volumetric discharge prediction quantiles (m3/s), NOT
calibrated flood exceedance probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def classify_interval_risk(
    uncertainty_lower: float,
    uncertainty_upper: float,
    flood_threshold: float,
) -> str:
    """Classify risk for a single prediction interval [lower, upper] against threshold."""
    try:
        low = float(uncertainty_lower)
        up = float(uncertainty_upper)
        thresh = float(flood_threshold)
    except (TypeError, ValueError):
        return "UNKNOWN"

    if not (np.isfinite(low) and np.isfinite(up) and np.isfinite(thresh)):
        return "UNKNOWN"
    if low < 0.0 or up < low or thresh <= 0.0:
        return "UNKNOWN"

    if up < thresh:
        return "NORMAL"
    if low >= thresh:
        return "HIGH_RISK"
    return "ALERT"


def classify_interval_risk_series(
    lower: np.ndarray,
    upper: np.ndarray,
    threshold: np.ndarray,
) -> np.ndarray:
    """Vectorized uncertainty-interval risk classification."""
    low = np.asarray(lower, dtype=np.float64)
    up = np.asarray(upper, dtype=np.float64)
    thresh = np.asarray(threshold, dtype=np.float64)

    valid = (
        np.isfinite(low)
        & np.isfinite(up)
        & np.isfinite(thresh)
        & (low >= 0.0)
        & (up >= low)
        & (thresh > 0.0)
    )

    cats = np.full(len(low), "UNKNOWN", dtype=object)
    cats[valid & (up < thresh)] = "NORMAL"
    cats[valid & (low < thresh) & (up >= thresh)] = "ALERT"
    cats[valid & (low >= thresh)] = "HIGH_RISK"
    return cats
