"""
Strict t-1 Causal Flood Classifier Experiment (Operationally Valid Issuance).

Preserves ALL original same-day-weather checkpoints (`models/flood_classifier/*`)
and benchmark results (`results/flood_classifier/*`), as well as all upstream
Option B discharge/GAT/quantile checkpoints (`models/regional_tcn/*`, `models/gat/*`,
`models/quantile/*`).

Key design:
1. Features use ONLY data strictly available before target day t:
   - Option B discharge forecasts (q10, q50, q90) from t-64..t-1 forcings.
   - Daily CAMELS-IND weather & soil moisture lagged by +1 calendar day (forcing_lag_days=1),
     with zero access to day-t or future weather observations.
   - Deterministic target-day calendar encoding (sin_doy, cos_doy) and static attributes.
2. Investigates probability calibration under basin prevalence shift using ONLY
   independent non-Narmada hydrological folds (5-fold OOF across Train basins + Val)
   before evaluating both raw and calibrated probabilities on Narmada Test.
3. Retains exact sensitivity cutoffs (0.11, 0.50, 0.61, 0.70, 0.80) alongside
   validation-selected rules, plus an experimental two-tier ALERT / HIGH_RISK design.
4. Evaluates 1980-2020 and 1999-2009 separately and per Narmada catchment (12004, 12020, 12026).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loaders import load_catchment_forcing, load_split_catchment_ids
from src.flood_classifier.calibration import (
    ProbabilityCalibrator,
    apply_prior_shift,
    classify_experimental_flood_tiers,
    evaluate_binary_flood_predictions,
    evaluate_event_level_detection,
    optimize_probability_threshold,
    select_best_calibrator,
)
from src.flood_classifier.classifier import SupervisedFloodClassifier
from src.flood_classifier.dataset import load_indofloods_tables
from src.flood_classifier.feature_builder import (
    NWP_FORECAST_REQUIREMENTS,
    RegionalQ98Estimator,
    assert_no_target_leakage,
    build_catchment_causal_features,
    get_classifier_feature_columns,
    load_raw_approved_static_subset,
)
from src.flood_classifier.label_generation import build_daily_flood_labels
from src.flood_risk.thresholds import normalize_catchment_id
from src.utils.reproducibility import set_seed

BENCH_CACHE_DIR = REPO_ROOT / "results" / "flood_classifier" / "cache"
BENCH_RES_DIR = REPO_ROOT / "results" / "flood_classifier"
NEW_MODEL_DIR = REPO_ROOT / "models" / "flood_classifier_strict_t1"
NEW_RES_DIR = REPO_ROOT / "results" / "flood_classifier_strict_t1"
NEW_CACHE_DIR = NEW_RES_DIR / "cache"
NEW_PLOTS_DIR = NEW_RES_DIR / "plots"


def build_strict_t1_feature_table(
    forecasts_df: pd.DataFrame,
    static_raw_df: pd.DataFrame,
    regional_q98_series: pd.Series,
    labels_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly t-1 causal features (`forcing_lag_days=1`) for one partition."""
    work = forecasts_df.copy()
    id_col = "catchment_id" if "catchment_id" in work.columns else "gauge_id"
    work["catchment_id"] = work[id_col].map(normalize_catchment_id)
    work["date"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m-%d")

    parts: List[pd.DataFrame] = []
    for cid, grp in work.groupby("catchment_id"):
        forcing_df = load_catchment_forcing(cid)
        s_row = static_raw_df.loc[cid]
        q98_est = float(regional_q98_series.loc[cid]) if cid in regional_q98_series.index else None
        df_c = build_catchment_causal_features(
            grp,
            forcing_df,
            s_row,
            regional_q98_est=q98_est,
            forcing_lag_days=1,
        )
        df_c["catchment_id"] = cid
        parts.append(df_c)

    feats = pd.concat(parts, ignore_index=True)
    if labels_df is None:
        return feats.reset_index(drop=True)

    merged = feats.merge(
        labels_df[["catchment_id", "date", "y_flood", "label_status", "flood_severity"]],
        on=["catchment_id", "date"],
        how="inner",
    )
    return merged[merged["y_flood"].isin([0, 1])].copy().reset_index(drop=True)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-bin Expected Calibration Error."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0 + 1e-12, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1]) if i < n_bins - 1 else (p >= edges[i]) & (p <= edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def calibration_metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    """Compute calibration & discrimination summary metrics for one probability vector."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    obs_prev = float(y.mean())
    brier_climo = obs_prev * (1.0 - obs_prev)
    brier = float(brier_score_loss(y, p))
    bss = float(1.0 - brier / brier_climo) if brier_climo > 0 else float("nan")
    ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
    ece = compute_ece(y, p, n_bins=10)
    has_both = len(np.unique(y)) > 1
    frac_u, mean_u = calibration_curve(y, p, n_bins=10, strategy="uniform") if has_both else (np.array([]), np.array([]))
    return {
        "n_samples": int(len(y)),
        "observed_prevalence": obs_prev,
        "mean_predicted_prob": float(p.mean()),
        "calibration_ratio": float(p.mean() / obs_prev) if obs_prev > 0 else float("nan"),
        "brier_score": brier,
        "brier_skill_score": bss,
        "log_loss": ll,
        "ece_uniform_10bin": ece,
        "pr_auc": float(average_precision_score(y, p)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if has_both else float("nan"),
        "uniform_curve": {
            "fraction_of_positives": frac_u.tolist(),
            "mean_predicted_value": mean_u.tolist(),
        },
    }


def run_independent_oof_calibration_study(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: List[str],
    xgb_cal_platt: ProbabilityCalibrator,
    xgb_cal_iso: ProbabilityCalibrator,
    val_raw_probs: np.ndarray,
) -> Tuple[pd.DataFrame, np.ndarray, float]:
    """
    Generate honest 5-fold hydrological OOF probabilities for the strict t-1 XGBoost classifier
    across the 5 independent train folds (never touching Narmada Test), and test how
    Validation-fitted vs Train-OOF-fitted vs prior-adjusted calibrators generalize across folds.
    """
    oof_assign = pd.read_csv(REPO_ROOT / "data" / "processed" / "oof_fold_assignments.csv", dtype={"gauge_id": str})
    oof_assign["catchment_id"] = oof_assign["gauge_id"].map(normalize_catchment_id)
    work = train_df.merge(oof_assign[["catchment_id", "oof_fold", "river_basin"]], on="catchment_id", how="left")
    assert work["oof_fold"].notna().all(), "Missing oof_fold assignment for train catchments."

    y_tr = work["y_flood"].to_numpy(dtype=int)
    y_val = val_df["y_flood"].to_numpy(dtype=int)
    oof_raw_probs = np.zeros(len(work), dtype=np.float64)

    for fold in sorted(work["oof_fold"].unique()):
        tr_idx = work["oof_fold"] != fold
        ho_idx = work["oof_fold"] == fold
        clf_k = SupervisedFloodClassifier(model_type="xgboost", feature_cols=feature_cols, random_state=42)
        clf_k.fit(work.loc[tr_idx], y_tr[tr_idx], X_val=val_df, y_val=y_val)
        oof_raw_probs[ho_idx] = clf_k.predict_proba(work.loc[ho_idx])

    val_prior = float(y_val.mean())
    oof_overall_prior = float(y_tr.mean())

    # Evaluate calibration across each independent hydrological fold
    rows: List[Dict[str, Any]] = []
    for fold, grp_idx in work.groupby("oof_fold").groups.items():
        idx = np.asarray(list(grp_idx), dtype=int)
        yf = y_tr[idx]
        pf_raw = oof_raw_probs[idx]
        basins = ",".join(sorted(work.loc[idx, "river_basin"].astype(str).unique().tolist()))

        # Leave-one-fold-out pooled OOF Platt fitted on the OTHER 4 train folds (independent prior)
        other_mask = work["oof_fold"].to_numpy() != fold
        cal_lofo_platt = ProbabilityCalibrator("platt").fit(oof_raw_probs[other_mask], y_tr[other_mask])
        other_prior = float(y_tr[other_mask].mean())

        variants = {
            "raw": pf_raw,
            "val_platt": xgb_cal_platt.transform(pf_raw),
            "val_isotonic": xgb_cal_iso.transform(pf_raw),
            "lofo_train_platt": cal_lofo_platt.transform(pf_raw),
            "val_platt_shifted_to_other_train_prior": apply_prior_shift(
                xgb_cal_platt.transform(pf_raw), source_prior=val_prior, target_prior=other_prior
            ),
        }
        for v_name, pv in variants.items():
            m = calibration_metrics_dict(yf, pv)
            rows.append(
                {
                    "fold": int(fold),
                    "basins": basins,
                    "calibration_variant": v_name,
                    "n_samples": m["n_samples"],
                    "observed_prevalence": m["observed_prevalence"],
                    "mean_predicted_prob": m["mean_predicted_prob"],
                    "calibration_ratio": m["calibration_ratio"],
                    "brier_score": m["brier_score"],
                    "brier_skill_score": m["brier_skill_score"],
                    "log_loss": m["log_loss"],
                    "ece_uniform_10bin": m["ece_uniform_10bin"],
                    "pr_auc": m["pr_auc"],
                    "roc_auc": m["roc_auc"],
                }
            )

    return pd.DataFrame(rows), oof_raw_probs, oof_overall_prior


def evaluate_threshold_point(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Compute day-level and event-level metrics at a threshold."""
    y = df["y_flood"].to_numpy(dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    preds = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    ev_df = df[["catchment_id", "date", "y_flood"]].copy()
    ev_df["flood_probability"] = p
    ev_df["flood_binary_pred"] = preds
    ev_1d = evaluate_event_level_detection(ev_df, tolerance_days=1)
    ev_0d = evaluate_event_level_detection(ev_df, tolerance_days=0)
    cy = float(len(df) / 365.25)
    return {
        "threshold": float(threshold),
        "n_days": int(len(df)),
        "catchment_years": cy,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "f1_5": float(fbeta_score(y, preds, beta=1.5, zero_division=0)),
        "f2": float(fbeta_score(y, preds, beta=2.0, zero_division=0)),
        "far": far,
        "alerts_total": int(tp + fp),
        "alerts_per_catchment_year": float((tp + fp) / cy) if cy > 0 else float("nan"),
        "events_total": int(ev_1d["events_total"]),
        "events_detected_pm1d": int(ev_1d["events_detected"]),
        "event_detection_rate_pm1d": float(ev_1d["event_detection_rate"]),
        "events_detected_0d": int(ev_0d["events_detected"]),
        "event_detection_rate_0d": float(ev_0d["event_detection_rate"]),
    }


def select_validation_and_reference_thresholds(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    saved_f15_thresh: float,
) -> List[Tuple[str, float, str, str]]:
    """
    Build ordered list of (rule_name, threshold, selection_source, description),
    strictly separating Validation-selected thresholds from fixed reference points.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 4)
    recs = []
    for t in grid:
        pred = (probs_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        recs.append(
            {
                "t": float(t),
                "far": far,
                "f05": fbeta_score(y_val, pred, beta=0.5, zero_division=0),
                "f1": f1_score(y_val, pred, zero_division=0),
                "f15": fbeta_score(y_val, pred, beta=1.5, zero_division=0),
                "f2": fbeta_score(y_val, pred, beta=2.0, zero_division=0),
            }
        )
    gdf = pd.DataFrame(recs)

    items: List[Tuple[str, float, str, str]] = [
        ("val_max_f2", float(gdf.loc[gdf["f2"].idxmax(), "t"]), "VALIDATION_SELECTED", "Max Validation F2 (beta=2.0)"),
        ("val_max_f15", float(saved_f15_thresh), "VALIDATION_SELECTED", "Max Validation F1.5 (beta=1.5)"),
        ("val_max_f1", float(gdf.loc[gdf["f1"].idxmax(), "t"]), "VALIDATION_SELECTED", "Max Validation F1 (beta=1.0)"),
        ("val_max_f05", float(gdf.loc[gdf["f05"].idxmax(), "t"]), "VALIDATION_SELECTED", "Max Validation F0.5 (beta=0.5)"),
    ]
    for cap, lbl in [(0.05, "5%"), (0.02, "2%"), (0.01, "1%"), (0.005, "0.5%"), (0.002, "0.2%"), (0.001, "0.1%")]:
        sub = gdf[gdf["far"] <= cap]
        if not sub.empty:
            items.append((f"val_far_le_{int(cap*1000):03d}", float(sub["t"].min()), "VALIDATION_SELECTED", f"Lowest threshold with Val FAR <= {lbl}"))

    # Fixed reference operating points retained for direct comparison with original benchmark
    for ref_t in [0.11, 0.50, 0.61, 0.70, 0.80]:
        items.append((f"fixed_{int(round(ref_t*100)):03d}", ref_t, "FIXED_REFERENCE", f"Fixed reference cutoff {ref_t:.2f}"))

    return items


def evaluate_two_tier_design(
    df: pd.DataFrame,
    probs: np.ndarray,
    alert_threshold: float,
    high_risk_threshold: float,
    design_name: str,
    split_name: str,
) -> Dict[str, Any]:
    """
    Evaluate an experimental two-tier ML alert system (NORMAL / ALERT / HIGH_RISK).
    Experimental classifier tiers only, NOT official CWC thresholds.
    """
    tiers = classify_experimental_flood_tiers(probs, alert_threshold, high_risk_threshold)
    y = df["y_flood"].to_numpy(dtype=int)
    n = len(y)
    cy = float(n / 365.25)

    # Combined screening tier (ALERT or HIGH_RISK, i.e., p >= alert_threshold)
    any_alert = evaluate_threshold_point(df, probs, threshold=alert_threshold)
    # High-confidence tier (HIGH_RISK only, i.e., p >= high_risk_threshold)
    high_only = evaluate_threshold_point(df, probs, threshold=high_risk_threshold)

    return {
        "design_name": design_name,
        "split": split_name,
        "alert_threshold": float(alert_threshold),
        "high_risk_threshold": float(high_risk_threshold),
        "n_days": int(n),
        "flood_days": int(y.sum()),
        "pct_normal": float((tiers == "NORMAL").mean() * 100.0),
        "pct_alert_tier_only": float((tiers == "ALERT").mean() * 100.0),
        "pct_high_risk_tier": float((tiers == "HIGH_RISK").mean() * 100.0),
        "any_alert_recall": any_alert["recall"],
        "any_alert_precision": any_alert["precision"],
        "any_alert_far": any_alert["far"],
        "any_alert_days_per_yr": any_alert["alerts_per_catchment_year"],
        "any_alert_events_detected": any_alert["events_detected_pm1d"],
        "events_total": any_alert["events_total"],
        "any_alert_event_rate": any_alert["event_detection_rate_pm1d"],
        "high_risk_recall": high_only["recall"],
        "high_risk_precision": high_only["precision"],
        "high_risk_far": high_only["far"],
        "high_risk_days_per_yr": high_only["alerts_per_catchment_year"],
        "high_risk_events_detected": high_only["events_detected_pm1d"],
        "high_risk_event_rate": high_only["event_detection_rate_pm1d"],
        "high_risk_fp": high_only["fp"],
        "high_risk_tp": high_only["tp"],
        "any_alert_fp": any_alert["fp"],
        "any_alert_tp": any_alert["tp"],
        "catchment_years": cy,
    }


def make_comparison_plots(
    bench_eval: Dict[str, Any],
    t1_xgb_cal_test_1980: Dict[str, Any],
    t1_xgb_raw_test_1980: Dict[str, Any],
    t1_xgb_oofplatt_test_1980: Dict[str, Any],
    t1_xgb_prior_test_1980: Dict[str, Any],
    sens_df: pd.DataFrame,
    bench_sens_df: pd.DataFrame,
) -> Dict[str, str]:
    """Create comparison plots saved strictly in results/flood_classifier_strict_t1/plots/."""
    NEW_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Reliability under shift on Narmada Test 1980-2020 (Raw vs Val-Iso vs OOF-Platt vs Prior-Shifted)
    fig, ax = plt.subplots(figsize=(7.6, 5.8))
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    for lbl, d, color, ls in [
        ("XGB Raw", t1_xgb_raw_test_1980, "#d62728", "--"),
        ("XGB Val-Isotonic (2.60% prior)", t1_xgb_cal_test_1980, "#1f77b4", "-"),
        ("XGB Train-OOF-Platt (0.94% prior)", t1_xgb_oofplatt_test_1980, "#2ca02c", "-."),
        ("XGB Val-Platt -> Train Prior (0.94%)", t1_xgb_prior_test_1980, "#9467bd", ":"),
    ]:
        c = d["uniform_curve"]
        ax.plot(
            c["mean_predicted_value"],
            c["fraction_of_positives"],
            marker="o",
            markersize=4.5,
            lw=2.0,
            color=color,
            linestyle=ls,
            label=f"{lbl}\n  (Brier={d['brier_score']:.4f}, LL={d['log_loss']:.4f}, ECE={d['ece_uniform_10bin']:.4f})",
        )
    ax.set_title("Strict t-1 XGBoost: Reliability Under Prevalence Shift\nHeld-Out Narmada Test (1980–2020, obs prev = 0.32%)", fontsize=11)
    ax.set_xlabel("Mean Predicted Probability (10 uniform bins)")
    ax.set_ylabel("Observed Flood Frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    p1 = NEW_PLOTS_DIR / "strict_t1_calibration_shift.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)

    # 2. Strict t-1 vs Same-Day-Weather Benchmark Threshold Trade-off (Test 1980-2020)
    s_t1 = sens_df[
        (sens_df["model"] == "xgboost")
        & (sens_df["calibrator"] == "val_isotonic")
        & (sens_df["split"] == "test_1980_2020")
    ].sort_values("threshold").drop_duplicates("threshold")
    s_bm = bench_sens_df[(bench_sens_df["model"] == "xgboost") & (bench_sens_df["split"] == "test_1980_2020")].sort_values("threshold").drop_duplicates("threshold")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    ax = axes[0]
    ax.plot(s_bm["alerts_per_catchment_year"], s_bm["event_detection_rate_pm1d"] * 100.0, "o--", color="#ff7f0e", lw=1.8, label="Benchmark (Same-day t weather)")
    ax.plot(s_t1["alerts_per_catchment_year"], s_t1["event_detection_rate_pm1d"] * 100.0, "s-", color="#1f77b4", lw=2.0, label="Strict t-1 Operational (Zero future weather)")
    for _, r in s_t1[s_t1["threshold"].isin([0.11, 0.50, 0.61, 0.70, 0.80]) | s_t1["rule"].str.startswith("val_far")].drop_duplicates("threshold").iterrows():
        ax.annotate(f"t={r['threshold']:.2f}", (r["alerts_per_catchment_year"], r["event_detection_rate_pm1d"] * 100.0), xytext=(4, -10), textcoords="offset points", fontsize=7.5)
    ax.set_title("Event Detection Rate vs Alert Burden\nHeld-Out Narmada Test (1980–2020)")
    ax.set_xlabel("Alert Days per Catchment-Year ((TP + FP) / basin-yr)")
    ax.set_ylabel("Event Detection Rate ±1d (%)")
    ax.set_ylim(20, 105)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    ax.plot(s_bm["threshold"], s_bm["precision"] * 100.0, "o--", color="#d62728", lw=1.6, label="Benchmark Precision (%)")
    ax.plot(s_t1["threshold"], s_t1["precision"] * 100.0, "s-", color="#2ca02c", lw=2.0, label="Strict t-1 Precision (%)")
    ax.plot(s_bm["threshold"], s_bm["far"] * 100.0, "^:", color="#ff7f0e", lw=1.5, label="Benchmark FAR (%)")
    ax.plot(s_t1["threshold"], s_t1["far"] * 100.0, "v-", color="#1f77b4", lw=1.8, label="Strict t-1 FAR (%)")
    ax.set_title("Precision & False Alarm Rate vs Probability Cutoff\nHeld-Out Narmada Test (1980–2020)")
    ax.set_xlabel("Decision Probability Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-2, 55)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    p2 = NEW_PLOTS_DIR / "strict_t1_vs_benchmark_tradeoff.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)

    return {
        "calibration_shift_plot": str(p1.relative_to(REPO_ROOT)),
        "tradeoff_comparison_plot": str(p2.relative_to(REPO_ROOT)),
    }


def main() -> None:
    t0 = time.time()
    set_seed(42)
    NEW_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    NEW_RES_DIR.mkdir(parents=True, exist_ok=True)
    NEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    NEW_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("STRICT T-1 OPERATIONAL FLOOD CLASSIFIER EXPERIMENT (ZERO FUTURE WEATHER)")
    print("=" * 88)

    # 1. Load frozen Option B discharge forecasts & INDOFLOODS labels
    df_oof_fc = pd.read_csv(BENCH_CACHE_DIR / "oof_train_forecasts_1980_2020.csv.gz", dtype={"gauge_id": str})
    df_val_fc = pd.read_csv(BENCH_CACHE_DIR / "val_forecasts_1980_2020.csv.gz", dtype={"gauge_id": str})
    df_test_fc = pd.read_csv(BENCH_CACHE_DIR / "test_matched_forecasts_1980_2020.csv.gz", dtype={"gauge_id": str})
    df_demo_fc = pd.read_csv(BENCH_CACHE_DIR / "demo_forecasts_1980_2020.csv.gz", dtype={"gauge_id": str})

    tables = load_indofloods_tables(REPO_ROOT / "data" / "raw" / "INDOFLOODS_dataset")
    matching_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    matching_df["camels_gauge_id"] = matching_df["camels_gauge_id"].fillna("").map(lambda s: normalize_catchment_id(s) if s else "")
    flow_df = pd.read_csv(REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "streamflow_timeseries" / "streamflow_observed.csv")

    labels_df = build_daily_flood_labels(
        matched_df=matching_df,
        events_df=tables["events"],
        camels_flow_df=flow_df,
        start_date="1980-01-01",
        end_date="2020-12-31",
        boundary_buffer_days=1,
        max_event_duration_days=60,
    )

    # Fit train-only RegionalQ98Estimator strictly on 169 SOURCE_GAUGED_TRAIN basins
    attr_dir = REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "attributes_csv"
    static_raw_df = load_raw_approved_static_subset(attr_dir)
    train_ids_all = load_split_catchment_ids()["train"]
    train_q98_vals = {}
    for gid in train_ids_all:
        col_key = str(int(gid))
        if col_key in flow_df.columns:
            s = flow_df[col_key].dropna()
            if len(s) >= 365:
                train_q98_vals[gid] = float(np.quantile(s.to_numpy(dtype=np.float64), 0.98))
    reg_q98 = RegionalQ98Estimator(alpha=1.0).fit(static_raw_df.loc[train_ids_all], pd.Series(train_q98_vals, dtype=float))
    regional_q98_all = reg_q98.predict(static_raw_df)
    joblib.dump(reg_q98, NEW_MODEL_DIR / "regional_q98_estimator.joblib")

    # 2. Build strict t-1 causal feature tables
    print("Building strict t-1 feature tables (`forcing_lag_days=1`)...")
    train_df = build_strict_t1_feature_table(
        df_oof_fc, static_raw_df, regional_q98_all, labels_df=labels_df[labels_df["partition_status"] == "SOURCE_GAUGED_TRAIN"]
    )
    val_df = build_strict_t1_feature_table(
        df_val_fc, static_raw_df, regional_q98_all, labels_df=labels_df[labels_df["partition_status"] == "HELD_OUT_GAUGED_VAL"]
    )
    test_full_df = build_strict_t1_feature_table(
        df_test_fc, static_raw_df, regional_q98_all, labels_df=labels_df[labels_df["partition_status"] == "HELD_OUT_GAUGED_TEST"]
    )
    test_9909_df = test_full_df[(test_full_df["date"] >= "1999-10-01") & (test_full_df["date"] <= "2009-09-30")].reset_index(drop=True)
    demo_df = build_strict_t1_feature_table(df_demo_fc, static_raw_df, regional_q98_all, labels_df=None)

    # Anti-leakage isolation assertions
    tr_ids = set(train_df["catchment_id"].unique())
    va_ids = set(val_df["catchment_id"].unique())
    te_ids = set(test_full_df["catchment_id"].unique())
    assert tr_ids.isdisjoint(va_ids)
    assert te_ids.isdisjoint(tr_ids)
    assert te_ids.isdisjoint(va_ids)
    assert not any(cid.startswith("12") for cid in tr_ids | va_ids), "Narmada catchment found in train/val!"

    feature_cols = get_classifier_feature_columns(include_regional_ratio=True, forcing_lag_days=1)
    assert_no_target_leakage(feature_cols)

    y_tr = train_df["y_flood"].to_numpy(dtype=int)
    y_val = val_df["y_flood"].to_numpy(dtype=int)
    y_tf = test_full_df["y_flood"].to_numpy(dtype=int)
    y_t99 = test_9909_df["y_flood"].to_numpy(dtype=int)

    # 3. Train Random Forest & XGBoost strictly on strict t-1 features
    print(f"Training strict t-1 classifiers ({len(feature_cols)} features | Train={len(train_df):,}, Val={len(val_df):,})...")
    trained: Dict[str, Any] = {}
    for m_type in ["random_forest", "xgboost"]:
        clf = SupervisedFloodClassifier(model_type=m_type, feature_cols=feature_cols, random_state=42)
        if m_type == "xgboost":
            clf.fit(train_df, y_tr, X_val=val_df, y_val=y_val)
        else:
            clf.fit(train_df, y_tr)
        clf.save(NEW_MODEL_DIR / f"{m_type}_strict_t1_classifier.joblib")
        clf.get_feature_importances().to_csv(NEW_RES_DIR / f"{m_type}_strict_t1_feature_importances.csv", header=["importance"])

        p_val_raw = clf.predict_proba(val_df)
        cal_best, cal_diag = select_best_calibrator(p_val_raw, y_val)
        cal_platt = ProbabilityCalibrator("platt").fit(p_val_raw, y_val)
        cal_iso = ProbabilityCalibrator("isotonic").fit(p_val_raw, y_val)
        p_val_best = cal_best.transform(p_val_raw)
        th_info = optimize_probability_threshold(y_val, p_val_best, beta=1.5)
        val_m = evaluate_binary_flood_predictions(y_val, p_val_best, threshold=th_info["best_threshold"])

        trained[m_type] = {
            "clf": clf,
            "cal_best": cal_best,
            "cal_platt": cal_platt,
            "cal_iso": cal_iso,
            "cal_diag": cal_diag,
            "thresh_info": th_info,
            "val_metrics": val_m,
            "p_val_raw": p_val_raw,
        }
        print(
            f"  {m_type.upper()}: Val PR-AUC={val_m['pr_auc']:.4f} | ROC-AUC={val_m['roc_auc']:.4f} | "
            f"Cal={cal_best.method} | Tuned F1.5 thr={th_info['best_threshold']:.2f}"
        )

    # Best strict t-1 model strictly by Validation PR-AUC
    best_type = max(trained.keys(), key=lambda k: trained[k]["val_metrics"]["pr_auc"])
    best_obj = trained[best_type]
    joblib.dump(
        {
            "experiment": "strict_t_minus_1_operational",
            "best_model_type": best_type,
            "feature_cols": feature_cols,
            "classifier": best_obj["clf"],
            "calibrator": best_obj["cal_best"],
            "decision_threshold": best_obj["thresh_info"]["best_threshold"],
            "regional_q98_estimator": reg_q98,
        },
        NEW_MODEL_DIR / "best_strict_t1_bundle.joblib",
    )

    # 4. Independent Cross-Basin Calibration Investigation (OOF Folds 0..4 + Val, ZERO Narmada Test)
    print("Running independent 5-fold hydrological OOF calibration study across non-Narmada basins...")
    oof_cal_df, oof_raw_probs, oof_overall_prior = run_independent_oof_calibration_study(
        train_df=train_df,
        val_df=val_df,
        feature_cols=feature_cols,
        xgb_cal_platt=trained["xgboost"]["cal_platt"],
        xgb_cal_iso=trained["xgboost"]["cal_iso"],
        val_raw_probs=trained["xgboost"]["p_val_raw"],
    )
    oof_cal_df.to_csv(NEW_RES_DIR / "independent_oof_calibration_study.csv", index=False)

    # Independent Train-OOF pooled Platt calibrator (0.943% prior, across 66 diverse basins)
    cal_oof_platt = ProbabilityCalibrator("platt").fit(oof_raw_probs, y_tr)
    fold4_prior = float(oof_cal_df.loc[(oof_cal_df["fold"] == 4) & (oof_cal_df["calibration_variant"] == "raw"), "observed_prevalence"].iloc[0])

    # 5. Evaluate Raw + Calibrated Probabilities on Val, Test 1980-2020, and Test 1999-2009
    cal_report: Dict[str, Any] = {}
    val_prior = float(y_val.mean())
    test_1980_prior = float(y_tf.mean())
    test_1999_prior = float(y_t99.mean())

    for m_type in ["random_forest", "xgboost"]:
        clf = trained[m_type]["clf"]
        c_pl = trained[m_type]["cal_platt"]
        c_iso = trained[m_type]["cal_iso"]

        p_raw_v = trained[m_type]["p_val_raw"]
        p_raw_tf = clf.predict_proba(test_full_df)
        p_raw_t99 = clf.predict_proba(test_9909_df)

        m_cal: Dict[str, Any] = {}
        variants_def = {
            "raw": (p_raw_v, p_raw_tf, p_raw_t99),
            "val_platt": (c_pl.transform(p_raw_v), c_pl.transform(p_raw_tf), c_pl.transform(p_raw_t99)),
            "val_isotonic": (c_iso.transform(p_raw_v), c_iso.transform(p_raw_tf), c_iso.transform(p_raw_t99)),
        }
        if m_type == "xgboost":
            variants_def["train_oof_platt_independent"] = (
                cal_oof_platt.transform(p_raw_v),
                cal_oof_platt.transform(p_raw_tf),
                cal_oof_platt.transform(p_raw_t99),
            )
            variants_def["val_platt_prior_shift_train_094pct"] = (
                apply_prior_shift(c_pl.transform(p_raw_v), val_prior, oof_overall_prior),
                apply_prior_shift(c_pl.transform(p_raw_tf), val_prior, oof_overall_prior),
                apply_prior_shift(c_pl.transform(p_raw_t99), val_prior, oof_overall_prior),
            )
            variants_def["val_platt_prior_shift_fold4_040pct"] = (
                apply_prior_shift(c_pl.transform(p_raw_v), val_prior, fold4_prior),
                apply_prior_shift(c_pl.transform(p_raw_tf), val_prior, fold4_prior),
                apply_prior_shift(c_pl.transform(p_raw_t99), val_prior, fold4_prior),
            )
            variants_def["oracle_prior_shift_diagnostic_only"] = (
                c_pl.transform(p_raw_v),
                apply_prior_shift(c_pl.transform(p_raw_tf), val_prior, test_1980_prior),
                apply_prior_shift(c_pl.transform(p_raw_t99), val_prior, test_1999_prior),
            )

        for v_name, (pv, ptf, pt99) in variants_def.items():
            m_cal[v_name] = {
                "val": calibration_metrics_dict(y_val, pv),
                "test_1980_2020": calibration_metrics_dict(y_tf, ptf),
                "test_1999_2009": calibration_metrics_dict(y_t99, pt99),
            }
        cal_report[m_type] = m_cal

    # 6. Threshold Sensitivity Analysis (retaining 0.11, 0.50, 0.61, 0.70, 0.80 + Val-selected)
    print("Computing threshold sensitivity & two-tier experimental alert tables...")
    sens_rows: List[Dict[str, Any]] = []
    val_selected_map: Dict[str, Dict[str, float]] = {}

    for m_type in ["xgboost", "random_forest"]:
        c_iso = trained[m_type]["cal_iso"]
        c_pl = trained[m_type]["cal_platt"]
        clf = trained[m_type]["clf"]

        # Evaluate primary isotonic probabilities (matching original benchmark structure)
        # and also XGBoost Train-OOF-Platt probabilities separately!
        prob_sets = [
            ("val_isotonic", c_iso.transform(trained[m_type]["p_val_raw"]), c_iso.transform(clf.predict_proba(test_full_df)), c_iso.transform(clf.predict_proba(test_9909_df)))
        ]
        if m_type == "xgboost":
            prob_sets.append(
                ("train_oof_platt", cal_oof_platt.transform(trained[m_type]["p_val_raw"]), cal_oof_platt.transform(clf.predict_proba(test_full_df)), cal_oof_platt.transform(clf.predict_proba(test_9909_df)))
            )

        for cal_label, pv, ptf, pt99 in prob_sets:
            f15_t = optimize_probability_threshold(y_val, pv, beta=1.5)["best_threshold"]
            op_list = select_validation_and_reference_thresholds(y_val, pv, saved_f15_thresh=f15_t)
            if m_type == "xgboost" and cal_label == "val_isotonic":
                val_selected_map = {r: t for r, t, src, _ in op_list if src == "VALIDATION_SELECTED"}

            for rule_name, thr, sel_src, desc in op_list:
                for sp_name, sp_df, sp_p in [("val_1980_2020", val_df, pv), ("test_1980_2020", test_full_df, ptf), ("test_1999_2009", test_9909_df, pt99)]:
                    m = evaluate_threshold_point(sp_df, sp_p, threshold=thr)
                    m.update(
                        {
                            "model": m_type,
                            "calibrator": cal_label,
                            "rule": rule_name,
                            "selection_source": sel_src,
                            "description": desc,
                            "split": sp_name,
                        }
                    )
                    sens_rows.append(m)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(NEW_RES_DIR / "threshold_sensitivity_strict_t1.csv", index=False)

    # 7. Two-Tier Experimental Alert Design (STRICTLY Validation-selected cutoffs)
    xgb_iso = trained["xgboost"]["cal_iso"]
    p_xgb_val_iso = xgb_iso.transform(trained["xgboost"]["p_val_raw"])
    p_xgb_tf_iso = xgb_iso.transform(trained["xgboost"]["clf"].predict_proba(test_full_df))
    p_xgb_t99_iso = xgb_iso.transform(trained["xgboost"]["clf"].predict_proba(test_9909_df))

    # Candidate pairs selected solely via Validation FAR constraints (Val FAR <= 2%/1% vs Val FAR <= 0.1% / fixed 0.50)
    t_far2 = val_selected_map.get("val_far_le_020", 0.14)
    t_far1 = val_selected_map.get("val_far_le_010", 0.20)
    t_far01 = val_selected_map.get("val_far_le_001", 0.60)
    tier_designs = [
        ("Val_FAR_le_2pct__to__Val_FAR_le_0.1pct", t_far2, max(t_far01, t_far2 + 0.05)),
        ("Val_FAR_le_1pct__to__Val_FAR_le_0.1pct", t_far1, max(t_far01, t_far1 + 0.05)),
        ("Val_MaxF15__to__Fixed_0.50", trained["xgboost"]["thresh_info"]["best_threshold"], 0.50),
    ]
    tier_rows: List[Dict[str, Any]] = []
    for d_name, ta, th in tier_designs:
        for sp_name, sp_df, sp_p in [("val_1980_2020", val_df, p_xgb_val_iso), ("test_1980_2020", test_full_df, p_xgb_tf_iso), ("test_1999_2009", test_9909_df, p_xgb_t99_iso)]:
            tier_rows.append(evaluate_two_tier_design(sp_df, sp_p, ta, th, d_name, sp_name))
    tier_df = pd.DataFrame(tier_rows)
    tier_df.to_csv(NEW_RES_DIR / "two_tier_alert_evaluation.csv", index=False)

    # 8. Per-Catchment Evaluation (12004, 12020, 12026) — Periods Kept Separate
    matching_lu = pd.read_csv(REPO_ROOT / "data" / "processed" / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    matching_lu["cid"] = matching_lu["camels_gauge_id"].map(normalize_catchment_id)
    pc_rows: List[Dict[str, Any]] = []
    t_best_f15 = trained["xgboost"]["thresh_info"]["best_threshold"]
    pc_thresholds = sorted(set([round(t_best_f15, 2), round(t_far1, 2), 0.11, 0.50, round(t_far01, 2), 0.61, 0.70]))

    for sp_name, sp_df, sp_p in [("test_1980_2020", test_full_df, p_xgb_tf_iso), ("test_1999_2009", test_9909_df, p_xgb_t99_iso)]:
        tmp = sp_df.copy().reset_index(drop=True)
        tmp["p_xgb"] = sp_p
        for cid, grp in tmp.groupby("catchment_id"):
            cid_str = normalize_catchment_id(cid)
            mi = matching_lu[matching_lu["cid"] == cid_str]
            station = str(mi["camels_site_name"].iloc[0]) if not mi.empty else cid_str
            yg = grp["y_flood"].to_numpy(dtype=int)
            pg = grp["p_xgb"].to_numpy(dtype=np.float64)
            has_both = len(np.unique(yg)) > 1
            pr_a = float(average_precision_score(yg, pg)) if has_both else float("nan")
            roc_a = float(roc_auc_score(yg, pg)) if has_both else float("nan")
            brier = float(brier_score_loss(yg, pg))
            ll = float(log_loss(yg, np.clip(pg, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
            for thr in pc_thresholds:
                m = evaluate_threshold_point(grp, pg, threshold=thr)
                pc_rows.append(
                    {
                        "period": sp_name,
                        "catchment_id": cid_str,
                        "station_name": station,
                        "model": "xgboost_strict_t1",
                        "threshold": thr,
                        "n_days": m["n_days"],
                        "flood_days": int(yg.sum()),
                        "events_total": m["events_total"],
                        "events_detected_pm1d": m["events_detected_pm1d"],
                        "events_detected_0d": m["events_detected_0d"],
                        "event_detection_rate_pm1d": m["event_detection_rate_pm1d"],
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "tn": m["tn"],
                        "fn": m["fn"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "f1": m["f1"],
                        "far": m["far"],
                        "alerts_per_catchment_year": m["alerts_per_catchment_year"],
                        "pr_auc": pr_a,
                        "roc_auc": roc_a,
                        "brier_score": brier,
                        "log_loss": ll,
                    }
                )
    pd.DataFrame(pc_rows).to_csv(NEW_RES_DIR / "per_catchment_strict_t1.csv", index=False)

    # 9. Operational 5 Ungauged Demo Catchments (Forward predictions ONLY; NO accuracy/labels)
    p_demo_iso = xgb_iso.transform(trained["xgboost"]["clf"].predict_proba(demo_df))
    primary_alert_t, primary_high_t = tier_designs[1][1], tier_designs[1][2]
    demo_tiers = classify_experimental_flood_tiers(p_demo_iso, primary_alert_t, primary_high_t)
    demo_out = demo_df[["catchment_id", "date", "q10", "q50", "q90"]].copy()
    demo_out["flood_probability_val_iso"] = p_demo_iso
    demo_out["experimental_tier"] = demo_tiers
    demo_summary = (
        demo_out.groupby("catchment_id")
        .agg(
            n_days=("date", "count"),
            n_normal=("experimental_tier", lambda s: int((s == "NORMAL").sum())),
            n_alert_tier=("experimental_tier", lambda s: int((s == "ALERT").sum())),
            n_high_risk_tier=("experimental_tier", lambda s: int((s == "HIGH_RISK").sum())),
            mean_prob=("flood_probability_val_iso", "mean"),
            max_prob=("flood_probability_val_iso", "max"),
        )
        .reset_index()
    )
    demo_summary.to_csv(NEW_RES_DIR / "demo_ungauged_strict_t1_summary.csv", index=False)

    # 10. Load original Same-Day-Weather Benchmark & generate comparison summary + plots
    bench_eval = json.loads((BENCH_RES_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    bench_sens = pd.read_csv(BENCH_RES_DIR / "threshold_sensitivity_val_selected.csv")
    plot_paths = make_comparison_plots(
        bench_eval=bench_eval,
        t1_xgb_cal_test_1980=cal_report["xgboost"]["val_isotonic"]["test_1980_2020"],
        t1_xgb_raw_test_1980=cal_report["xgboost"]["raw"]["test_1980_2020"],
        t1_xgb_oofplatt_test_1980=cal_report["xgboost"]["train_oof_platt_independent"]["test_1980_2020"],
        t1_xgb_prior_test_1980=cal_report["xgboost"]["val_platt_prior_shift_train_094pct"]["test_1980_2020"],
        sens_df=sens_df,
        bench_sens_df=bench_sens,
    )

    summary_payload = {
        "experiment": "strict_t_minus_1_operational",
        "preserved_benchmark_note": "Original same-day-weather models & metrics in models/flood_classifier/ and results/flood_classifier/ were NOT modified.",
        "nwp_data_requirements": NWP_FORECAST_REQUIREMENTS,
        "strict_t1_feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "dataset_counts": {
            "train_rows": int(len(train_df)),
            "train_flood_days": int(y_tr.sum()),
            "train_prevalence": float(y_tr.mean()),
            "val_rows": int(len(val_df)),
            "val_flood_days": int(y_val.sum()),
            "val_prevalence": float(y_val.mean()),
            "test_1980_2020_rows": int(len(test_full_df)),
            "test_1980_2020_flood_days": int(y_tf.sum()),
            "test_1980_2020_prevalence": float(y_tf.mean()),
            "test_1999_2009_rows": int(len(test_9909_df)),
            "test_1999_2009_flood_days": int(y_t99.sum()),
            "test_1999_2009_prevalence": float(y_t99.mean()),
        },
        "best_model_type_by_val_pr_auc": best_type,
        "val_tuned_f15_thresholds": {k: float(trained[k]["thresh_info"]["best_threshold"]) for k in ["random_forest", "xgboost"]},
        "calibration_comparison": cal_report,
        "primary_two_tier_design": {
            "name": tier_designs[1][0],
            "alert_threshold": primary_alert_t,
            "high_risk_threshold": primary_high_t,
            "note": "Experimental ML classifier categories only; NOT official CWC warning thresholds.",
        },
        "plots": plot_paths,
        "duration_sec": round(time.time() - t0, 1),
    }
    (NEW_RES_DIR / "strict_t1_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nStrict t-1 experiment completed in {summary_payload['duration_sec']}s -> {NEW_RES_DIR}")


if __name__ == "__main__":
    main()
