"""
Strictly causal feature engineering for the Track B Supervised Flood Classifier.

Combines:
1. Out-of-sample discharge forecast distribution features (q10, q50, q90, spread,
   specific runoff, causal forecast surges/rolling maxima).
2. Optional train-only regional flood-threshold ratio (never uses test y_true).
3. Causal CAMELS-IND daily meteorology & soil moisture up to forecast day t.
4. Anti-leakage static catchment physiographic descriptors.

Strictly forbids target streamflow (y_true), future forcings, or CAMELS-IND
hydrological signatures (camels_ind_hydro.csv) as input features.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.flood_risk.thresholds import normalize_catchment_id

FORBIDDEN_FEATURE_KEYWORDS = {
    "y_true",
    "y_flood",
    "streamflow_observed",
    "observed_flow",
    "q_mean",
    "runoff_ratio",
    "slope_fdc",
    "bfi",
    "reservoir_index",
    "flow_availability",
    "dis_av_cms",
    "ord_flow",
    "lstm_pred_streamflow",
}

APPROVED_STATIC_SUBSET = [
    "ghi_area",
    "elev_mean",
    "slope_mean",
    "dpsbar",
    "p_mean",
    "aridity_p_pet",
    "num_dams",
    "res_store_sum",
    "soil_conductivity_top",
    "soil_depth",
    "sand_frac_top",
    "clay_frac_top",
    "trees_frac",
    "crops_frac",
    "built_area_frac",
]

CAUSAL_FORCING_COLS = [
    "prcp(mm/day)",
    "tmax(C)",
    "tmin(C)",
    "rel_hum(%)",
    "pet_gleam(mm/day)",
    "sm_lvl1(kg/m2)",
    "sm_lvl2(kg/m2)",
    "sm_lvl3(kg/m2)",
    "sm_lvl4(kg/m2)",
]

# Explicit data schema required when supplying historical/operational day-t NWP forecasts
NWP_FORECAST_REQUIREMENTS = {
    "issuance_cycle": "Issued on day t-1 (e.g., 00 UTC / 12 UTC) for valid forecast day t (24h lead)",
    "spatial_aggregation": "Catchment-averaged over CAMELS-IND basin boundaries (matching catchment_mean_forcings)",
    "required_columns": list(CAUSAL_FORCING_COLS),
    "recommended_sources": [
        "IMD NWP GFS/WRF operational archives (India)",
        "ECMWF TIGGE / IFS Control & Ensemble reforecasts",
        "NOAA GEFSv12 1980-2019 reforecasts (aligned 24h lead)",
    ],
    "anti_leakage_note": (
        "Classifier must be trained and evaluated on NWP forecast forcings (never trained on observed "
        "CAMELS-IND day-t weather and tested on noisy NWP forecasts without bias/spread alignment)."
    ),
}

REGIONAL_PREDICTOR_COLS = ["ghi_area", "p_mean", "elev_mean", "slope_mean", "aridity_p_pet"]


class RegionalQ98Estimator:
    """
    Leakage-free log-linear Ridge regressor predicting a catchment's statistical Q98
    from static physiographic descriptors, fitted STRICTLY on training catchments.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.model = Ridge(alpha=alpha)
        self.feature_cols = list(REGIONAL_PREDICTOR_COLS)
        self.medians_: Dict[str, float] = {}
        self.is_fitted_: bool = False

    def _prepare_X(self, static_df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        df = static_df[self.feature_cols].copy()
        for col in self.feature_cols:
            vals = pd.to_numeric(df[col], errors="coerce")
            if fit:
                med = float(vals.median()) if vals.notna().any() else 0.0
                self.medians_[col] = med
            vals = vals.fillna(self.medians_[col])
            df[col] = vals
        df["ghi_area"] = np.log1p(np.maximum(df["ghi_area"].to_numpy(dtype=np.float64), 0.0))
        df["p_mean"] = np.log1p(np.maximum(df["p_mean"].to_numpy(dtype=np.float64), 0.0))
        return df.to_numpy(dtype=np.float64)

    def fit(self, train_static_df: pd.DataFrame, train_q98_series: pd.Series) -> "RegionalQ98Estimator":
        valid = train_q98_series.notna() & np.isfinite(train_q98_series) & (train_q98_series > 0.0)
        aligned_ids = [cid for cid in train_q98_series.index[valid] if cid in train_static_df.index]
        if len(aligned_ids) < 5:
            raise ValueError("Insufficient valid training catchments to fit RegionalQ98Estimator.")
        X = self._prepare_X(train_static_df.loc[aligned_ids], fit=True)
        y_log = np.log1p(train_q98_series.loc[aligned_ids].to_numpy(dtype=np.float64))
        self.model.fit(X, y_log)
        self.is_fitted_ = True
        return self

    def predict(self, static_df: pd.DataFrame) -> pd.Series:
        if not self.is_fitted_:
            raise RuntimeError("RegionalQ98Estimator must be fitted before calling predict().")
        X = self._prepare_X(static_df, fit=False)
        pred_log = self.model.predict(X)
        pred_q98 = np.maximum(np.expm1(pred_log), 1.0)
        return pd.Series(pred_q98, index=static_df.index, name="regional_q98_est")


def load_raw_approved_static_subset(camels_attr_dir: str | object) -> pd.DataFrame:
    """
    Load raw (unscaled) approved static descriptors from CAMELS-IND attributes_csv/,
    strictly excluding camels_ind_hydro.csv and camels_ind_name.csv.
    """
    from pathlib import Path

    attr_dir = Path(camels_attr_dir)
    tables = ["topo", "clim", "soil", "land", "anth"]
    merged: Optional[pd.DataFrame] = None
    for tbl in tables:
        df_t = pd.read_csv(attr_dir / f"camels_ind_{tbl}.csv", dtype={"gauge_id": str})
        df_t["gauge_id"] = df_t["gauge_id"].map(normalize_catchment_id)
        if merged is None:
            merged = df_t
        else:
            merged = merged.merge(df_t, on="gauge_id", how="inner")

    assert merged is not None
    # Domain-safe zero fill for dam-free catchments
    for c in ["num_dams", "res_store_sum"]:
        if c in merged.columns:
            merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0.0)

    merged = merged.set_index("gauge_id")
    out = merged[APPROVED_STATIC_SUBSET].copy()
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _lagged_forcing_name(col: str, lag_days: int) -> str:
    """Map raw forcing / rolling feature name to its deterministic lag-k identifier."""
    base_map = {
        "prcp(mm/day)": "prcp",
        "prcp_roll_3d_sum": "prcp_roll_3d_sum",
        "prcp_roll_7d_sum": "prcp_roll_7d_sum",
        "prcp_roll_14d_sum": "prcp_roll_14d_sum",
        "tmax(C)": "tmax",
        "tmin(C)": "tmin",
        "rel_hum(%)": "rel_hum",
        "pet_gleam(mm/day)": "pet_gleam",
        "sm_lvl1(kg/m2)": "sm_lvl1",
        "sm_lvl2(kg/m2)": "sm_lvl2",
        "sm_lvl3(kg/m2)": "sm_lvl3",
        "sm_lvl4(kg/m2)": "sm_lvl4",
    }
    stem = base_map.get(col, col)
    return f"{stem}_lag{lag_days}"


def build_catchment_causal_features(
    preds_df: pd.DataFrame,
    forcing_df: pd.DataFrame,
    static_row: pd.Series,
    regional_q98_est: Optional[float] = None,
    forcing_lag_days: int = 0,
) -> pd.DataFrame:
    """
    Build daily classifier features for one catchment.

    Args:
        preds_df: DataFrame with columns ['date', 'q10', 'q50', 'q90'] for 1 catchment
            (Option B discharge quantiles issued from forcings t-64..t-1).
        forcing_df: Raw daily forcing DataFrame for the same catchment.
        static_row: Approved static attributes Series (index includes APPROVED_STATIC_SUBSET).
        regional_q98_est: Optional train-fitted regional Q98 estimate (m3/s).
        forcing_lag_days: Number of days to lag meteorological & soil forcing relative to
            target day t. `0` reproduces the original same-day-weather benchmark; `1` enforces
            strict operational causality (only weather/soil observed up to t-1).

    Returns:
        DataFrame with 'date' and causal feature columns (zero y_true leakage).
    """
    if forcing_lag_days < 0:
        raise ValueError(f"forcing_lag_days must be >= 0, got {forcing_lag_days}")

    p = preds_df[["date", "q10", "q50", "q90"]].copy()
    p["date_dt"] = pd.to_datetime(p["date"])
    p = p.sort_values("date_dt").reset_index(drop=True)

    f = forcing_df.copy()
    f["date_dt"] = pd.to_datetime(f[["year", "month", "day"]])
    f = f.sort_values("date_dt").drop_duplicates(subset=["date_dt"]).reset_index(drop=True)

    met_cols = [
        "prcp(mm/day)",
        "prcp_roll_3d_sum",
        "prcp_roll_7d_sum",
        "prcp_roll_14d_sum",
        "tmax(C)",
        "tmin(C)",
        "rel_hum(%)",
        "pet_gleam(mm/day)",
        "sm_lvl1(kg/m2)",
        "sm_lvl2(kg/m2)",
        "sm_lvl3(kg/m2)",
        "sm_lvl4(kg/m2)",
    ]

    if forcing_lag_days > 0 and not f.empty:
        # Reindex onto contiguous daily calendar so shift(k) strictly means t - k calendar days
        full_dates = pd.date_range(f["date_dt"].min(), f["date_dt"].max(), freq="D")
        f = f.set_index("date_dt").reindex(full_dates).rename_axis("date_dt").reset_index()

    # Compute backward-looking rolling precipitation features on full forcing history
    f["prcp_roll_3d_sum"] = f["prcp(mm/day)"].rolling(3, min_periods=1).sum()
    f["prcp_roll_7d_sum"] = f["prcp(mm/day)"].rolling(7, min_periods=1).sum()
    f["prcp_roll_14d_sum"] = f["prcp(mm/day)"].rolling(14, min_periods=1).sum()

    # Calendar seasonality for target day t is deterministic in advance (no observation leakage)
    doy = f["date_dt"].dt.dayofyear.to_numpy(dtype=np.float64)
    f["sin_doy"] = np.sin(2.0 * np.pi * doy / 365.25)
    f["cos_doy"] = np.cos(2.0 * np.pi * doy / 365.25)

    if forcing_lag_days > 0:
        rename_map = {}
        for c in met_cols:
            lag_name = _lagged_forcing_name(c, forcing_lag_days)
            f[lag_name] = f[c].shift(forcing_lag_days)
            rename_map[c] = lag_name
        keep_met = [rename_map[c] for c in met_cols]
    else:
        keep_met = met_cols

    keep_forcing = ["date_dt"] + keep_met + ["sin_doy", "cos_doy"]
    merged = p.merge(f[keep_forcing], on="date_dt", how="left")

    # Discharge forecast distribution & causal dynamics
    q10 = pd.to_numeric(merged["q10"], errors="coerce").clip(lower=0.0)
    q50 = pd.to_numeric(merged["q50"], errors="coerce").clip(lower=0.0)
    q90 = pd.to_numeric(merged["q90"], errors="coerce").clip(lower=0.0)

    area = float(static_row.get("ghi_area", np.nan))
    area_safe = area if (np.isfinite(area) and area > 1.0) else 1.0

    merged["q10"] = q10
    merged["q50"] = q50
    merged["q90"] = q90
    merged["interval_width"] = np.maximum(q90 - q10, 0.0)
    merged["relative_spread"] = merged["interval_width"] / np.maximum(q50, 1e-3)
    merged["q50_log1p"] = np.log1p(q50)
    merged["q90_log1p"] = np.log1p(q90)
    merged["specific_q50"] = q50 / area_safe
    merged["specific_q90"] = q90 / area_safe

    merged["q50_diff_1d"] = q50.diff(1).fillna(0.0)
    merged["q50_diff_3d"] = q50.diff(3).fillna(0.0)
    merged["q50_roll_3d_max"] = q50.rolling(3, min_periods=1).max()
    merged["q50_roll_7d_max"] = q50.rolling(7, min_periods=1).max()
    merged["q50_roll_7d_mean"] = q50.rolling(7, min_periods=1).mean()
    roll_30_mean = q50.rolling(30, min_periods=1).mean()
    merged["q50_surge_30d"] = q50 / np.maximum(roll_30_mean, 1.0)

    if regional_q98_est is not None and np.isfinite(regional_q98_est) and regional_q98_est > 0.0:
        merged["regional_q98_est"] = float(regional_q98_est)
        merged["regional_risk_ratio"] = q50 / float(regional_q98_est)
        merged["regional_q90_ratio"] = q90 / float(regional_q98_est)
    else:
        merged["regional_q98_est"] = np.nan
        merged["regional_risk_ratio"] = np.nan
        merged["regional_q90_ratio"] = np.nan

    for col in APPROVED_STATIC_SUBSET:
        merged[col] = float(static_row.get(col, np.nan))

    merged["date"] = merged["date_dt"].dt.strftime("%Y-%m-%d")
    merged = merged.drop(columns=["date_dt"])

    assert_no_target_leakage(merged.columns)
    return merged


def get_classifier_feature_columns(
    include_regional_ratio: bool = True,
    forcing_lag_days: int = 0,
) -> List[str]:
    """Return deterministic ordered list of classifier input feature names."""
    if forcing_lag_days < 0:
        raise ValueError(f"forcing_lag_days must be >= 0, got {forcing_lag_days}")

    forecast_cols = [
        "q10",
        "q50",
        "q90",
        "interval_width",
        "relative_spread",
        "q50_log1p",
        "q90_log1p",
        "specific_q50",
        "specific_q90",
        "q50_diff_1d",
        "q50_diff_3d",
        "q50_roll_3d_max",
        "q50_roll_7d_max",
        "q50_roll_7d_mean",
        "q50_surge_30d",
    ]
    if include_regional_ratio:
        forecast_cols.extend(["regional_q98_est", "regional_risk_ratio", "regional_q90_ratio"])

    raw_met_cols = [
        "prcp(mm/day)",
        "prcp_roll_3d_sum",
        "prcp_roll_7d_sum",
        "prcp_roll_14d_sum",
        "tmax(C)",
        "tmin(C)",
        "rel_hum(%)",
        "pet_gleam(mm/day)",
        "sm_lvl1(kg/m2)",
        "sm_lvl2(kg/m2)",
        "sm_lvl3(kg/m2)",
        "sm_lvl4(kg/m2)",
    ]
    met_cols = (
        [_lagged_forcing_name(c, forcing_lag_days) for c in raw_met_cols]
        if forcing_lag_days > 0
        else raw_met_cols
    )
    forcing_cols = met_cols + ["sin_doy", "cos_doy"]
    return forecast_cols + forcing_cols + APPROVED_STATIC_SUBSET


def assert_no_target_leakage(columns: Sequence[str]) -> None:
    """Raise AssertionError if any forbidden target or streamflow signature column appears."""
    lowered = {str(c).lower() for c in columns}
    for kw in FORBIDDEN_FEATURE_KEYWORDS:
        assert kw not in lowered, f"CRITICAL LEAKAGE: forbidden column '{kw}' found in classifier features!"
