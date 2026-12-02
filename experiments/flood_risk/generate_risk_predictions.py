"""
Track A: Generate Threshold-Based Flood-Risk Predictions & Visualizations.

Uses:
- Pre-1999-10-01 historical observed discharge to build retrospective Q98 (and Q95
  sensitivity) statistical high-flow thresholds in data/processed/flood_thresholds.csv
  (with min_valid_days=365; insufficient stations become UNKNOWN).
- Option B continuous forecasts (1999-10-01 to 2009-09-30) from
  results/quantile/quantile_test_predictions.csv.gz (q50 point + [q10, q90] bounds).

Outputs:
- data/processed/flood_thresholds.csv
- results/flood_risk/flood_risk_predictions.csv
- results/flood_risk/plots/*.png
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.flood_risk.thresholds import (
    build_preperiod_statistical_thresholds,
    save_flood_thresholds,
    normalize_catchment_id,
)
from src.flood_risk.risk_classifier import (
    RiskBoundaries,
    classify_predictions_dataframe,
)


def plot_discharge_vs_threshold(
    df_site: pd.DataFrame,
    obs_site: pd.DataFrame,
    gid: str,
    save_path: Path,
) -> None:
    """Plot predicted discharge + [Q10, Q90] uncertainty band against catchment threshold."""
    d = df_site.merge(obs_site[["date", "y_true"]], on="date", how="left").copy()
    d["date_dt"] = pd.to_datetime(d["date"])
    # Zoom to 2003-2006 monsoon window for legible inspection if full 10y is dense
    zoom = d[(d["date_dt"] >= "2003-06-01") & (d["date_dt"] <= "2006-11-30")].copy()
    if zoom.empty:
        zoom = d

    fig, ax = plt.subplots(figsize=(13, 4.8), dpi=150)
    ax.fill_between(
        zoom["date_dt"],
        zoom["uncertainty_lower"],
        zoom["uncertainty_upper"],
        color="#38bdf8",
        alpha=0.30,
        label="Option B [Q10, Q90] Interval",
    )
    ax.plot(zoom["date_dt"], zoom["y_true"], color="#0f172a", lw=1.3, alpha=0.85, label="Observed Flow")
    ax.plot(zoom["date_dt"], zoom["predicted_discharge"], color="#0284c7", lw=1.5, label="Predicted Q50")

    thresh = zoom["flood_threshold"].dropna()
    if not thresh.empty:
        t_val = float(thresh.iloc[0])
        ax.axhline(t_val, color="#dc2626", ls="--", lw=1.6, label=f"Pre-1999 Q98 Proxy ({t_val:,.1f} m³/s)")
        ax.axhline(0.70 * t_val, color="#f59e0b", ls=":", lw=1.3, label=f"Alert Boundary 0.70×T ({0.70*t_val:,.1f} m³/s)")

    ax.set_title(f"Track A — Gauge {gid}: Discharge Forecast vs. Pre-1999 Q98 Proxy Threshold (2003–2006)", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Discharge (m³/s)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_risk_timeline(df_site: pd.DataFrame, gid: str, save_path: Path) -> None:
    """Plot daily Track A risk categories and risk ratio over 1999-2009."""
    d = df_site.copy()
    d["date_dt"] = pd.to_datetime(d["date"])
    cat_map = {"NORMAL": 0, "ALERT": 1, "HIGH_RISK": 2, "UNKNOWN": -1}
    color_map = {"NORMAL": "#22c55e", "ALERT": "#f59e0b", "HIGH_RISK": "#ef4444", "UNKNOWN": "#94a3b8"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 5.2), dpi=150, sharex=True)
    ax1.plot(d["date_dt"], d["risk_ratio"], color="#1d4ed8", lw=1.0, label="Risk Ratio (Q50 / Threshold)")
    ax1.axhline(0.70, color="#f59e0b", ls=":", lw=1.2, label="Alert Boundary (0.70)")
    ax1.axhline(1.00, color="#ef4444", ls="--", lw=1.4, label="High-Risk Boundary (1.00)")
    ax1.set_ylabel("Risk Ratio")
    ax1.set_title(f"Track A — Gauge {gid}: Daily Risk Ratio & Category Timeline (1999–2009)", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.5)

    for cat, val in cat_map.items():
        sub = d[d["risk_category"] == cat]
        if not sub.empty:
            ax2.scatter(sub["date_dt"], [val] * len(sub), color=color_map[cat], s=8, label=f"{cat} ({len(sub)}d)")

    ax2.set_yticks([-1, 0, 1, 2])
    ax2.set_yticklabels(["UNKNOWN", "NORMAL", "ALERT", "HIGH_RISK"])
    ax2.set_xlabel("Date")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(loc="upper right", ncol=4, fontsize=8.5)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def plot_catchment_risk_summary(risk_df: pd.DataFrame, save_path: Path) -> None:
    """Plot stacked catchment-wise frequency of risk categories across all 37 test basins."""
    counts = pd.crosstab(risk_df["catchment_id"], risk_df["risk_category"])
    for col in ["NORMAL", "ALERT", "HIGH_RISK", "UNKNOWN"]:
        if col not in counts.columns:
            counts[col] = 0
    counts = counts[["NORMAL", "ALERT", "HIGH_RISK", "UNKNOWN"]]
    pct = counts.div(counts.sum(axis=1), axis=0) * 100.0
    pct = pct.sort_values(["HIGH_RISK", "ALERT", "UNKNOWN"], ascending=False)

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=150)
    pct.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#22c55e", "#f59e0b", "#ef4444", "#94a3b8"],
        width=0.82,
    )
    ax.set_title("Track A — Catchment-Wise Flood-Risk Category Distribution (37 Test Basins, 1999–2009)", fontweight="bold")
    ax.set_xlabel("Catchment Gauge ID")
    ax.set_ylabel("Percentage of Days (%)")
    ax.legend(title="Risk Category", bbox_to_anchor=(1.01, 1), loc="upper left")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def main() -> None:
    print("=" * 80)
    print("TRACK A: THRESHOLD-BASED FLOOD-RISK PREDICTION GENERATION")
    print("=" * 80)

    pred_file = REPO_ROOT / "results" / "quantile" / "quantile_test_predictions.csv.gz"
    hist_obs_file = REPO_ROOT / "results" / "baseline" / "xgboost_test_predictions.csv.gz"
    test_meta_file = REPO_ROOT / "data" / "processed" / "candidate_unseen_test_catchments.csv"

    assert pred_file.exists(), f"Missing {pred_file}"
    assert hist_obs_file.exists(), f"Missing {hist_obs_file}"
    assert test_meta_file.exists(), f"Missing {test_meta_file}"

    df_test_meta = pd.read_csv(test_meta_file, dtype={"gauge_id": str})
    test_ids = sorted(df_test_meta["gauge_id"].map(normalize_catchment_id).unique().tolist())
    assert len(test_ids) == 37, f"Expected 37 test catchments, got {len(test_ids)}"

    # Build pre-1999-10-01 Q98 thresholds strictly from pre-evaluation historical y_true
    df_hist = pd.read_csv(hist_obs_file, usecols=["date", "gauge_id", "y_true"])
    thresholds_q98 = build_preperiod_statistical_thresholds(
        obs_df=df_hist,
        catchment_ids=test_ids,
        quantile=0.98,
        cutoff_date="1999-10-01",
        min_valid_days=365,
    )
    thresh_path = save_flood_thresholds(
        thresholds_q98, REPO_ROOT / "data" / "processed" / "flood_thresholds.csv"
    )
    n_valid_t = int(thresholds_q98["threshold_value"].notna().sum())
    print(f"Saved Track A Q98 proxy thresholds to {thresh_path} ({n_valid_t}/37 valid, {37 - n_valid_t} UNKNOWN).")

    # Also save Q95 sensitivity table under results/flood_risk/
    thresholds_q95 = build_preperiod_statistical_thresholds(
        obs_df=df_hist,
        catchment_ids=test_ids,
        quantile=0.95,
        cutoff_date="1999-10-01",
        min_valid_days=365,
    )
    save_flood_thresholds(thresholds_q95, REPO_ROOT / "results" / "flood_risk" / "flood_thresholds_q95_sensitivity.csv")

    # Classify Option B 1999-2009 continuous predictions
    df_preds = pd.read_csv(pred_file)
    df_preds["gauge_id"] = df_preds["gauge_id"].map(normalize_catchment_id)
    df_preds["date_str"] = pd.to_datetime(df_preds["date"]).dt.strftime("%Y-%m-%d")

    boundaries = RiskBoundaries(alert_ratio=0.70, high_risk_ratio=1.00)
    risk_df = classify_predictions_dataframe(
        predictions_df=df_preds,
        thresholds_df=thresholds_q98,
        boundaries=boundaries,
        id_col="gauge_id",
        date_col="date",
        discharge_col="q50",
        lower_col="q10",
        upper_col="q90",
    )

    out_csv = REPO_ROOT / "results" / "flood_risk" / "flood_risk_predictions.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    risk_df.to_csv(out_csv, index=False)
    print(f"Saved {len(risk_df):,} Track A risk rows to {out_csv}.")
    print("Point risk_category counts:\n", risk_df["risk_category"].value_counts().to_string())
    print("Uncertainty interval counts:\n", risk_df["uncertainty_risk_category"].value_counts().to_string())

    # Visualizations
    plots_dir = REPO_ROOT / "results" / "flood_risk" / "plots"
    plot_catchment_risk_summary(risk_df, plots_dir / "catchment_risk_summary.png")

    rep_gauges = ["08013", "08029", "12026", "12004"]
    for gid in rep_gauges:
        sub_risk = risk_df[risk_df["catchment_id"] == gid]
        sub_obs = df_preds[df_preds["gauge_id"] == gid][["date_str", "y_true"]].rename(columns={"date_str": "date"})
        if not sub_risk.empty:
            plot_discharge_vs_threshold(sub_risk, sub_obs, gid, plots_dir / f"discharge_vs_threshold_{gid}.png")
            plot_risk_timeline(sub_risk, gid, plots_dir / f"risk_timeline_{gid}.png")

    print(f"Saved Track A diagnostic plots to {plots_dir}.")


if __name__ == "__main__":
    main()
