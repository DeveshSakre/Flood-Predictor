"""
Flood threshold loading, validation, and provenance management for Track A.

Every catchment threshold records its numerical value (m3/s), source, derivation
method, confidence/quality tier, and limitations. Missing or unreliable thresholds
are preserved as NaN so downstream classifiers return UNKNOWN rather than inventing
arbitrary values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Union
import numpy as np
import pandas as pd

REQUIRED_THRESHOLD_COLUMNS = [
    "catchment_id",
    "threshold_value",
    "threshold_unit",
    "threshold_source",
    "threshold_method",
    "confidence_or_quality",
    "notes",
]


def normalize_catchment_id(cid: Union[str, int]) -> str:
    """Standardize catchment identifier into a 5-character zero-padded string."""
    s = str(cid).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(5)


def validate_thresholds_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns, normalize IDs, and coerce invalid thresholds to NaN."""
    missing_cols = [c for c in REQUIRED_THRESHOLD_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Threshold DataFrame missing required columns: {missing_cols}")

    out = df.copy()
    out["catchment_id"] = out["catchment_id"].map(normalize_catchment_id)
    if out["catchment_id"].duplicated().any():
        dups = out.loc[out["catchment_id"].duplicated(), "catchment_id"].tolist()
        raise ValueError(f"Duplicate catchment_id values in thresholds table: {dups}")

    vals = pd.to_numeric(out["threshold_value"], errors="coerce")
    invalid_mask = (~np.isfinite(vals)) | (vals <= 0.0)
    vals = vals.where(~invalid_mask, np.nan)
    out["threshold_value"] = vals.astype(float)

    for col in ["threshold_unit", "threshold_source", "threshold_method", "confidence_or_quality", "notes"]:
        out[col] = out[col].fillna("").astype(str)

    return out[REQUIRED_THRESHOLD_COLUMNS].sort_values("catchment_id").reset_index(drop=True)


def load_flood_thresholds(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load and validate a flood thresholds metadata CSV file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Flood threshold file not found: {path}")
    df = pd.read_csv(path, dtype={"catchment_id": str})
    return validate_thresholds_dataframe(df)


def save_flood_thresholds(df: pd.DataFrame, filepath: Union[str, Path]) -> Path:
    """Validate and save flood threshold metadata CSV to disk."""
    validated = validate_thresholds_dataframe(df)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated.to_csv(path, index=False)
    return path


def build_preperiod_statistical_thresholds(
    obs_df: pd.DataFrame,
    catchment_ids: Iterable[Union[str, int]],
    quantile: float = 0.98,
    cutoff_date: str = "1999-10-01",
    min_valid_days: int = 365,
    date_col: str = "date",
    id_col: str = "gauge_id",
    obs_col: str = "y_true",
) -> pd.DataFrame:
    """
    Compute retrospective statistical high-flow proxy thresholds (e.g. Q98 or Q95)
    strictly from historical observations strictly prior to `cutoff_date`.

    Important limitation:
        Uses pre-evaluation observed discharge from the test catchment, so this
        supports Track A retrospective pseudo-ungauged evaluation only—not genuinely
        zero-observation ungauged deployment and not official CWC danger levels.
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")

    df = obs_df[[date_col, id_col, obs_col]].copy()
    df[id_col] = df[id_col].map(normalize_catchment_id)
    df[date_col] = pd.to_datetime(df[date_col])
    df[obs_col] = pd.to_numeric(df[obs_col], errors="coerce")

    cutoff_ts = pd.Timestamp(cutoff_date)
    df_pre = df[df[date_col] < cutoff_ts]

    q_label = f"Q{int(round(quantile * 100))}"
    records = []
    for raw_cid in catchment_ids:
        cid = normalize_catchment_id(raw_cid)
        sub = df_pre[df_pre[id_col] == cid][obs_col].dropna()
        sub = sub[np.isfinite(sub) & (sub >= 0.0)]
        n_valid = int(len(sub))

        if n_valid < min_valid_days:
            records.append(
                {
                    "catchment_id": cid,
                    "threshold_value": np.nan,
                    "threshold_unit": "m3/s",
                    "threshold_source": "UNAVAILABLE",
                    "threshold_method": f"pre_{cutoff_date}_empirical_{q_label}",
                    "confidence_or_quality": "UNAVAILABLE",
                    "notes": (
                        f"Insufficient pre-{cutoff_date} observed discharge days "
                        f"({n_valid} < {min_valid_days}); classified as UNKNOWN."
                    ),
                }
            )
            continue

        val = float(np.quantile(sub.to_numpy(dtype=np.float64), quantile))
        if not np.isfinite(val) or val <= 0.0:
            records.append(
                {
                    "catchment_id": cid,
                    "threshold_value": np.nan,
                    "threshold_unit": "m3/s",
                    "threshold_source": "UNAVAILABLE",
                    "threshold_method": f"pre_{cutoff_date}_empirical_{q_label}",
                    "confidence_or_quality": "UNAVAILABLE",
                    "notes": (
                        f"Computed {q_label} is non-positive ({val:.4f} m3/s) over "
                        f"{n_valid} pre-{cutoff_date} days; classified as UNKNOWN."
                    ),
                }
            )
            continue

        quality = "PROXY_HIGH_COVERAGE" if n_valid >= 3650 else "PROXY_MODERATE_COVERAGE"
        records.append(
            {
                "catchment_id": cid,
                "threshold_value": val,
                "threshold_unit": "m3/s",
                "threshold_source": (
                    f"CAMELS-IND historical observed discharge (< {cutoff_date}, "
                    f"statistical {q_label} proxy; NOT official CWC danger threshold)"
                ),
                "threshold_method": f"pre_{cutoff_date}_empirical_{q_label}",
                "confidence_or_quality": quality,
                "notes": (
                    f"Empirical {q_label} computed over {n_valid} valid pre-{cutoff_date} daily "
                    f"observations. Retrospective pseudo-ungauged benchmark proxy only."
                ),
            }
        )

    return validate_thresholds_dataframe(pd.DataFrame(records))


def merge_official_cwc_thresholds(
    base_thresholds: pd.DataFrame,
    official_thresholds: pd.DataFrame,
) -> pd.DataFrame:
    """
    Override proxy thresholds with official CWC/government discharge thresholds
    where valid official values exist.
    """
    base = validate_thresholds_dataframe(base_thresholds).set_index("catchment_id")
    official = validate_thresholds_dataframe(official_thresholds).set_index("catchment_id")

    for cid, row in official.iterrows():
        if pd.notna(row["threshold_value"]) and row["threshold_value"] > 0.0:
            base.loc[cid] = row

    return validate_thresholds_dataframe(base.reset_index())
