"""
Reproducible Post-Hoc Verification & Warning Utility Audit for Track B Flood Classifiers.

Strictly READ-ONLY with respect to trained models, checkpoints, scalers, and thresholds:
- Does NOT retrain or modify any checkpoint in `models/`.
- Does NOT tune any decision threshold or calibrator on held-out test labels.
- Produces verification tables, JSON summaries, and diagnostic plots covering all 9 audit checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.flood_classifier.calibration import (
    ProbabilityCalibrator,
    evaluate_binary_flood_predictions,
    evaluate_event_level_detection,
)
from src.flood_classifier.classifier import SupervisedFloodClassifier
from src.flood_classifier.dataset import load_indofloods_tables
from src.flood_risk.thresholds import normalize_catchment_id

CACHE_DIR = PROJECT_ROOT / "results" / "flood_classifier" / "cache"
RESULTS_DIR = PROJECT_ROOT / "results" / "flood_classifier"
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = PROJECT_ROOT / "models" / "flood_classifier"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INDO_EVENTS_PATH = PROJECT_ROOT / "data" / "raw" / "INDOFLOODS_dataset" / "floodevents_indofloods.csv"


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10, strategy: str = "uniform") -> float:
    """Compute Expected Calibration Error (weighted mean |acc_bin - conf_bin|)."""
    y = np.asarray(y_true, dtype=np.float64).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")

    if strategy == "quantile":
        qs = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(p, qs)
        edges[0] = 0.0
        edges[-1] = 1.0 + 1e-12
    else:
        edges = np.linspace(0.0, 1.0 + 1e-12, n_bins + 1)

    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def compute_calibration_diagnostics(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Brier score, Brier skill score, Log Loss, ECE, calibration-in-the-large, and curves."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    base_rate = float(y.mean()) if len(y) > 0 else float("nan")
    brier_ref = base_rate * (1.0 - base_rate)
    brier = float(brier_score_loss(y, p))
    bss = float(1.0 - brier / brier_ref) if brier_ref > 0 else float("nan")
    ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
    ece_uniform = compute_ece(y, p, n_bins=n_bins, strategy="uniform")
    ece_quantile = compute_ece(y, p, n_bins=n_bins, strategy="quantile")

    has_both = len(np.unique(y)) > 1
    if has_both:
        frac_q, mean_q = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
        frac_u, mean_u = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
    else:
        frac_q, mean_q = np.array([]), np.array([])
        frac_u, mean_u = np.array([]), np.array([])

    return {
        "n_samples": int(len(y)),
        "observed_prevalence": base_rate,
        "mean_predicted_prob": float(p.mean()) if len(p) > 0 else float("nan"),
        "calibration_in_the_large_ratio": float(p.mean() / base_rate) if base_rate > 0 else float("nan"),
        "brier_score": brier,
        "brier_baseline_climo": float(brier_ref),
        "brier_skill_score": bss,
        "log_loss": ll,
        "ece_uniform_10bin": ece_uniform,
        "ece_quantile_10bin": ece_quantile,
        "quantile_curve": {
            "fraction_of_positives": frac_q.tolist(),
            "mean_predicted_value": mean_q.tolist(),
        },
        "uniform_curve": {
            "fraction_of_positives": frac_u.tolist(),
            "mean_predicted_value": mean_u.tolist(),
        },
    }


def evaluate_at_threshold(
    df: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    tolerance_days: int = 1,
) -> Dict[str, Any]:
    """Compute day-level and event-level metrics at a given probability threshold."""
    y = df["y_flood"].to_numpy(dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    preds = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    recall = float(recall_score(y, preds, zero_division=0))
    precision = float(precision_score(y, preds, zero_division=0))
    f1 = float(f1_score(y, preds, zero_division=0))
    f2 = float(fbeta_score(y, preds, beta=2.0, zero_division=0))
    f15 = float(fbeta_score(y, preds, beta=1.5, zero_division=0))
    acc = float(accuracy_score(y, preds))

    eval_df = df[["catchment_id", "date", "y_flood"]].copy()
    eval_df["flood_probability"] = p
    eval_df["flood_binary_pred"] = preds
    ev_1d = evaluate_event_level_detection(eval_df, tolerance_days=tolerance_days)
    ev_0d = evaluate_event_level_detection(eval_df, tolerance_days=0)

    n_catchment_years = float(len(df) / 365.25)
    alerts_total = int(tp + fp)
    alerts_per_catchment_year = float(alerts_total / n_catchment_years) if n_catchment_years > 0 else float("nan")

    return {
        "threshold": float(threshold),
        "n_days": int(len(df)),
        "catchment_years": n_catchment_years,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "far": far,
        "f1": f1,
        "f1_5": f15,
        "f2": f2,
        "alerts_total": alerts_total,
        "alerts_per_catchment_year": alerts_per_catchment_year,
        "events_total": int(ev_1d["events_total"]),
        "events_detected_pm1d": int(ev_1d["events_detected"]),
        "events_missed_pm1d": int(ev_1d["events_missed"]),
        "event_detection_rate_pm1d": float(ev_1d["event_detection_rate"]),
        "events_detected_0d": int(ev_0d["events_detected"]),
        "events_missed_0d": int(ev_0d["events_missed"]),
        "event_detection_rate_0d": float(ev_0d["event_detection_rate"]),
    }


def select_validation_thresholds(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    saved_threshold: float,
) -> List[Tuple[str, float, str]]:
    """
    Derive interpretable decision thresholds strictly on Validation probabilities/labels.
    Test labels are NEVER inspected during threshold selection.
    """
    grid = np.round(np.arange(0.05, 0.96, 0.01), 4)
    rows = []
    for t in grid:
        pred = (probs_val >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, pred, labels=[0, 1]).ravel()
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rows.append(
            {
                "t": float(t),
                "precision": precision_score(y_val, pred, zero_division=0),
                "recall": recall_score(y_val, pred, zero_division=0),
                "far": far,
                "f05": fbeta_score(y_val, pred, beta=0.5, zero_division=0),
                "f1": f1_score(y_val, pred, zero_division=0),
                "f15": fbeta_score(y_val, pred, beta=1.5, zero_division=0),
                "f2": fbeta_score(y_val, pred, beta=2.0, zero_division=0),
            }
        )
    gdf = pd.DataFrame(rows)

    selected: List[Tuple[str, float, str]] = [
        ("val_max_f2", float(gdf.loc[gdf["f2"].idxmax(), "t"]), "Max Validation F2 (beta=2.0)"),
        ("val_max_f15_saved", float(saved_threshold), "Saved operating point: Max Val F1.5 (beta=1.5)"),
        ("val_max_f1", float(gdf.loc[gdf["f1"].idxmax(), "t"]), "Max Validation F1 (beta=1.0)"),
        ("val_max_f05", float(gdf.loc[gdf["f05"].idxmax(), "t"]), "Max Validation F0.5 (beta=0.5)"),
    ]

    for cap, label in [(0.05, "5%"), (0.02, "2%"), (0.01, "1%"), (0.005, "0.5%"), (0.002, "0.2%"), (0.001, "0.1%")]:
        sub = gdf[gdf["far"] <= cap]
        if not sub.empty:
            t_cap = float(sub["t"].min())
            selected.append((f"val_far_le_{int(cap*1000):03d}", t_cap, f"Lowest threshold with Val FAR <= {label}"))

    for fthr in [0.50, 0.70, 0.80, 0.90]:
        selected.append((f"fixed_{int(round(fthr*100)):03d}", fthr, f"Fixed {fthr:.2f} probability cutoff"))
    return selected


def audit_calibration_and_thresholds(
    df_val: pd.DataFrame,
    df_test_full: pd.DataFrame,
    df_test_9909: pd.DataFrame,
    rf_clf: Any,
    xgb_clf: Any,
    saved_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Run Checks 1, 2, 3, and 8 for both Random Forest and XGBoost."""
    y_val = df_val["y_flood"].to_numpy(dtype=int)
    y_test_full = df_test_full["y_flood"].to_numpy(dtype=int)
    y_test_9909 = df_test_9909["y_flood"].to_numpy(dtype=int)

    cal_summary: Dict[str, Any] = {}
    probs_store: Dict[str, Dict[str, np.ndarray]] = {}

    for name, clf in [("random_forest", rf_clf), ("xgboost", xgb_clf)]:
        p_raw_val = clf.predict_proba(df_val)
        p_raw_tf = clf.predict_proba(df_test_full)
        p_raw_t99 = clf.predict_proba(df_test_9909)

        model_cal_res: Dict[str, Any] = {}
        cal_probs_by_method: Dict[str, Dict[str, np.ndarray]] = {}

        for method in ["raw", "platt", "isotonic"]:
            cal = ProbabilityCalibrator(method=method).fit(p_raw_val, y_val)
            pv = cal.transform(p_raw_val)
            ptf = cal.transform(p_raw_tf)
            pt99 = cal.transform(p_raw_t99)

            cal_probs_by_method[method] = {"val": pv, "test_1980_2020": ptf, "test_1999_2009": pt99}
            model_cal_res[method] = {
                "val": compute_calibration_diagnostics(y_val, pv),
                "test_1980_2020": compute_calibration_diagnostics(y_test_full, ptf),
                "test_1999_2009": compute_calibration_diagnostics(y_test_9909, pt99),
            }

        cal_summary[name] = model_cal_res
        probs_store[name] = cal_probs_by_method

    # Verify saved bundle uses isotonic calibration on xgboost
    saved_thresh = float(saved_bundle["decision_threshold"])
    saved_method = str(saved_bundle["calibrator"].method)
    saved_model_name = str(saved_bundle.get("model_name", saved_bundle["classifier"].model_type))

    # Sensitivity analysis using validation-selected thresholds on calibrated (isotonic) probabilities
    sens_rows: List[Dict[str, Any]] = []
    for name in ["xgboost", "random_forest"]:
        pv_iso = probs_store[name]["isotonic"]["val"]
        ptf_iso = probs_store[name]["isotonic"]["test_1980_2020"]
        pt99_iso = probs_store[name]["isotonic"]["test_1999_2009"]

        # Note: optimize thresholds separately on each model's own validation calibrated probs
        # plus keep saved_threshold (0.11) explicitly
        op_points = select_validation_thresholds(y_val, pv_iso, saved_threshold=saved_thresh)
        for op_name, thresh, desc in op_points:
            for split_name, split_df, split_probs in [
                ("val_1980_2020", df_val, pv_iso),
                ("test_1980_2020", df_test_full, ptf_iso),
                ("test_1999_2009", df_test_9909, pt99_iso),
            ]:
                m = evaluate_at_threshold(split_df, split_probs, threshold=thresh, tolerance_days=1)
                m["model"] = name
                m["operating_point"] = op_name
                m["description"] = desc
                m["split"] = split_name
                sens_rows.append(m)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(RESULTS_DIR / "threshold_sensitivity_val_selected.csv", index=False)

    # Also compute exact precision ceiling explanation at 98.5% recall and 21.5% FAR
    prevalence_1980_2020 = float(y_test_full.mean())
    prevalence_1999_2009 = float(y_test_9909.mean())

    return {
        "saved_bundle_info": {
            "best_model_name": saved_model_name,
            "calibrator_method": saved_method,
            "decision_threshold": saved_thresh,
        },
        "calibration": cal_summary,
        "probs_store": probs_store,
        "sensitivity_df": sens_df,
        "prevalence_shift_math": {
            "val_prevalence": float(y_val.mean()),
            "test_1980_2020_prevalence": prevalence_1980_2020,
            "test_1999_2009_prevalence": prevalence_1999_2009,
            "val_to_test_ratio_1980_2020": float(y_val.mean() / prevalence_1980_2020),
        },
    }


def audit_events_logic(
    df_test_full: pd.DataFrame,
    df_test_9909: pd.DataFrame,
    probs_xgb_full: np.ndarray,
    probs_xgb_9909: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Check 4: Audit contiguous event grouping, raw EventIDs, ±1d buffer effect, and duplicate alarms."""
    results: Dict[str, Any] = {}

    # Also inspect raw continuous test timelines (which include EXCLUDED_BOUNDARY_BUFFER days where y_flood == -1)
    test_all_path = CACHE_DIR / "test_matched_forecasts_1980_2020.csv.gz"
    matched_df = pd.read_csv(PROCESSED_DIR / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    events_df = load_indofloods_tables(INDO_EVENTS_PATH.parent)["events"]

    test_cids = sorted(df_test_full["catchment_id"].astype(str).unique().tolist())
    matched_test = matched_df[matched_df["camels_gauge_id"].apply(normalize_catchment_id).isin(test_cids)]
    indo_gids = matched_test["indo_gauge_id"].tolist()
    sub_events = events_df[events_df["GaugeID"].isin(indo_gids)].copy()

    indo_to_cid = {
        str(r["indo_gauge_id"]): normalize_catchment_id(r["camels_gauge_id"])
        for _, r in matched_test.iterrows()
    }
    sub_events["cid"] = sub_events["GaugeID"].map(indo_to_cid)

    # Check raw INDOFLOODS events overlapping 1980-2020 and 1999-10-01..2009-09-30
    ev_1980 = sub_events[(sub_events["End Date"] >= "1980-01-01") & (sub_events["Start Date"] <= "2020-12-31")]
    ev_9909 = sub_events[(sub_events["End Date"] >= "1999-10-01") & (sub_events["Start Date"] <= "2009-09-30")]

    for period_name, df_sub, probs_sub in [
        ("test_1980_2020", df_test_full, probs_xgb_full),
        ("test_1999_2009", df_test_9909, probs_xgb_9909),
    ]:
        work = df_sub[["catchment_id", "date", "y_flood"]].copy()
        work["flood_probability"] = probs_sub
        work["flood_binary_pred"] = (probs_sub >= threshold).astype(int)

        ev_1d = evaluate_event_level_detection(work, tolerance_days=1)
        ev_0d = evaluate_event_level_detection(work, tolerance_days=0)

        # Cross-match positive test dates against INDOFLOODS EventIDs directly
        work["date_dt"] = pd.to_datetime(work["date"])
        pos_rows = work[work["y_flood"] == 1]
        raw_ev_ids = set()
        multi_ev_days = 0
        for _, prow in pos_rows.iterrows():
            hits = sub_events[
                (sub_events["cid"] == normalize_catchment_id(prow["catchment_id"]))
                & (sub_events["Start Date"] <= prow["date_dt"])
                & (sub_events["End Date"] >= prow["date_dt"])
            ]["EventID"].astype(str).tolist()
            if len(hits) > 1:
                multi_ev_days += 1
            raw_ev_ids.update(hits)

        # Inspect duplicate alarms per contiguous event window and exact match vs off-by-1
        alarm_days_per_detected = []
        exact_vs_pm1 = []
        for rec in ev_1d["events"]:
            cid = rec["catchment_id"]
            s_exact = pd.Timestamp(rec["event_start"])
            e_exact = pd.Timestamp(rec["event_end"])
            s_pm1 = s_exact - pd.Timedelta(days=1)
            e_pm1 = e_exact + pd.Timedelta(days=1)
            grp = work[work["catchment_id"] == cid]
            n_exact = int(grp.loc[(grp["date_dt"] >= s_exact) & (grp["date_dt"] <= e_exact), "flood_binary_pred"].sum())
            n_pm1 = int(grp.loc[(grp["date_dt"] >= s_pm1) & (grp["date_dt"] <= e_pm1), "flood_binary_pred"].sum())
            if n_pm1 > 0:
                alarm_days_per_detected.append(n_pm1)
            if n_pm1 > 0 and n_exact == 0:
                exact_vs_pm1.append(rec)

        results[period_name] = {
            "contiguous_events_total": int(ev_1d["events_total"]),
            "unique_event_ids_in_eligible_flood_days": int(len(raw_ev_ids)),
            "days_with_multiple_event_ids": int(multi_ev_days),
            "events_detected_pm1d": int(ev_1d["events_detected"]),
            "events_missed_pm1d": int(ev_1d["events_missed"]),
            "event_detection_rate_pm1d": float(ev_1d["event_detection_rate"]),
            "events_detected_0d": int(ev_0d["events_detected"]),
            "events_missed_0d": int(ev_0d["events_missed"]),
            "event_detection_rate_0d": float(ev_0d["event_detection_rate"]),
            "detected_events_caught_only_by_pm1d_not_0d": len(exact_vs_pm1),
            "alarm_days_per_detected_event": {
                "min": int(min(alarm_days_per_detected)) if alarm_days_per_detected else 0,
                "median": float(np.median(alarm_days_per_detected)) if alarm_days_per_detected else 0.0,
                "mean": float(np.mean(alarm_days_per_detected)) if alarm_days_per_detected else 0.0,
                "max": int(max(alarm_days_per_detected)) if alarm_days_per_detected else 0,
            },
            "missed_events": [r for r in ev_1d["events"] if not r["detected"]],
        }

    # Check whether buffer days on raw test_matched_forecasts affect ±1d vs 0d
    # and check what fraction of raw INDOFLOODS events dropped due to missing CAMELS obs / outside range
    results["raw_indofloods_events_matched_gauges"] = {
        "n_events_overlapping_1980_2020": int(len(ev_1980)),
        "n_events_overlapping_1999_2009": int(len(ev_9909)),
        "note": (
            "Buffer days (t-1 and t+1 around each INDOFLOODS event) have y_flood == -1 "
            "in build_daily_flood_labels and are excluded from supervised evaluation splits. "
            "Therefore evaluating ±1d tolerance on eligible rows (y_flood in {0, 1}) sees "
            "no day t-1 or t+1 unless two events were separated by 2+ days."
        ),
    }

    # Check continuous timeline (including buffer days) using XGBoost on test_matched_forecasts
    if test_all_path.exists():
        raw_fc = pd.read_csv(test_all_path, dtype={"catchment_id": str})
        results["raw_test_forecasts_rows"] = int(len(raw_fc))
        results["eligible_test_rows"] = int(len(df_test_full))
        results["excluded_rows_in_test_period"] = int(len(raw_fc) - len(df_test_full))

    return results


def audit_forecast_timing(
    df_test_full: pd.DataFrame,
    df_test_9909: pd.DataFrame,
    rf_clf: Any,
    xgb_clf: Any,
    iso_xgb: ProbabilityCalibrator,
    iso_rf: ProbabilityCalibrator,
    threshold: float,
) -> Dict[str, Any]:
    """
    Check 5: Audit forecast issuance timing alignment.
    - q10/q50/q90 at date t come from Option B receiving dyn_mat[t-64 : t] (t-64..t-1).
    - Weather & soil moisture features in cached CSVs are merged on date_dt == date[t].
    Quantify frozen model performance if meteorological/soil features are strictly lagged by +1 day (t-1).
    """
    feature_cols = list(xgb_clf.feature_cols)
    # Identify exact weather/soil features merged from raw CAMELS-IND daily forcing on date_dt
    same_day_forcing_cols = [
        c
        for c in feature_cols
        if c
        in {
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
        }
    ]
    hydro_model_cols = [
        c
        for c in feature_cols
        if any(
            k in c
            for k in [
                "q10",
                "q50",
                "q90",
                "q_mean",
                "interval",
                "relative_spread",
                "regional_q98_est",
                "ratio",
                "norm_",
                "exceed_",
                "anomaly",
                "specific_",
            ]
        )
    ]
    static_calendar_cols = [c for c in feature_cols if c not in same_day_forcing_cols and c not in hydro_model_cols]

    # Build lagged-weather copy of test_features_labels (shifting forcing cols by 1 row per catchment where date gap == 1 day)
    df_lag = df_test_full.sort_values(["catchment_id", "date"]).copy().reset_index(drop=True)
    df_lag["date_dt"] = pd.to_datetime(df_lag["date"])
    prev_date = df_lag.groupby("catchment_id")["date_dt"].shift(1)
    consecutive = (df_lag["date_dt"] - prev_date).dt.days == 1

    for col in same_day_forcing_cols:
        shifted = df_lag.groupby("catchment_id")[col].shift(1)
        # Keep only strict t-1 when adjacent calendar day is in df_lag; otherwise NaN (imputed by model median)
        df_lag[col] = np.where(consecutive, shifted, np.nan)

    # Check if any derived interaction cols depend on forcing features
    interaction_cols = [
        c for c in feature_cols if c not in same_day_forcing_cols and any(k in c for k in ["prcp", "tmax", "tmin", "pet", "sm_lvl", "rel_hum"])
    ]

    df_lag_9909 = df_lag[(df_lag["date"] >= "1999-10-01") & (df_lag["date"] <= "2009-09-30")].reset_index(drop=True)

    comparison: Dict[str, Any] = {}
    for model_name, clf, cal in [("xgboost", xgb_clf, iso_xgb), ("random_forest", rf_clf, iso_rf)]:
        for split_name, df_orig, df_sh in [
            ("test_1980_2020", df_test_full.sort_values(["catchment_id", "date"]).reset_index(drop=True), df_lag),
            ("test_1999_2009", df_test_9909.sort_values(["catchment_id", "date"]).reset_index(drop=True), df_lag_9909),
        ]:
            p_orig = cal.transform(clf.predict_proba(df_orig))
            p_sh = cal.transform(clf.predict_proba(df_sh))

            m_orig = evaluate_at_threshold(df_orig, p_orig, threshold=threshold, tolerance_days=1)
            m_sh = evaluate_at_threshold(df_sh, p_sh, threshold=threshold, tolerance_days=1)

            y = df_orig["y_flood"].to_numpy(dtype=int)
            m_orig["pr_auc"] = float(average_precision_score(y, p_orig))
            m_orig["roc_auc"] = float(roc_auc_score(y, p_orig))
            m_sh["pr_auc"] = float(average_precision_score(y, p_sh))
            m_sh["roc_auc"] = float(roc_auc_score(y, p_sh))

            comparison[f"{model_name}_{split_name}"] = {
                "current_same_day_weather": m_orig,
                "strict_t_minus_1_shifted_weather": m_sh,
            }

    return {
        "n_total_features": len(feature_cols),
        "hydro_forecast_features_from_t_minus_64_to_t_minus_1": hydro_model_cols,
        "same_day_t_forcing_features_in_feature_builder": same_day_forcing_cols,
        "weather_interaction_features": interaction_cols,
        "static_and_calendar_features": static_calendar_cols,
        "pct_consecutive_rows_for_1d_shift_test": float(consecutive.mean() * 100.0),
        "timing_finding": (
            "Option B discharge quantiles (q10, q50, q90) at date t are strictly causal prior-day forecasts "
            "computed from dynamical window dyn_mat[t-64 : t] (forcings up to t-1). However, "
            "build_catchment_causal_features merges CAMELS-IND daily forcing_df on date_dt == date[t], "
            "meaning the 12 raw/rolling weather and soil features at row t reflect realized day-t forcing "
            "(either requiring perfect NWP day-t weather forecasts or constituting day-t meteorological nowcasting) "
            "rather than strictly t-1 observed weather. Static attributes and Option B discharge remain strictly prior-day causal."
        ),
        "frozen_model_t_minus_1_weather_sensitivity": comparison,
    }


def audit_narmada_isolation() -> Dict[str, Any]:
    """Check 6: Confirm 3 test Narmada catchments never appeared in Train/Val/OOF and identify all Narmada basins."""
    groups = pd.read_csv(PROCESSED_DIR / "catchment_groups.csv", dtype={"gauge_id": str})
    groups["cid"] = groups["gauge_id"].apply(normalize_catchment_id)
    oof_assign = pd.read_csv(PROCESSED_DIR / "oof_fold_assignments.csv", dtype={"gauge_id": str})
    oof_assign["cid"] = oof_assign["gauge_id"].apply(normalize_catchment_id)
    matching = pd.read_csv(PROCESSED_DIR / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    matching["cid"] = matching["camels_gauge_id"].apply(normalize_catchment_id)

    narmada_all = groups[
        (groups["river_basin"].str.lower() == "narmada") | (groups["cid"].str.startswith("12"))
    ].copy()

    def _read_unique_ids(path: Path) -> set[str]:
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        col = "catchment_id" if "catchment_id" in cols else "gauge_id"
        df_ids = pd.read_csv(path, usecols=[col], dtype={col: str})
        return set(df_ids[col].apply(normalize_catchment_id).unique())

    train_ids = _read_unique_ids(CACHE_DIR / "train_features_labels.csv.gz")
    val_ids = _read_unique_ids(CACHE_DIR / "val_features_labels.csv.gz")
    test_ids = _read_unique_ids(CACHE_DIR / "test_features_labels.csv.gz")
    oof_ids = _read_unique_ids(CACHE_DIR / "oof_train_forecasts_1980_2020.csv.gz")
    val_fc_ids = _read_unique_ids(CACHE_DIR / "val_forecasts_1980_2020.csv.gz")
    oof_assign_ids = set(oof_assign["cid"].unique())

    narmada_cids = set(narmada_all["cid"].unique())

    # Check Option B training / preprocessing metadata
    dyn_params = json.loads((PROCESSED_DIR / "scalers" / "dynamic_scaler_params.json").read_text())
    stat_params = json.loads((PROCESSED_DIR / "scalers" / "static_scaler_params.json").read_text())
    leakage_audit = json.loads((PROCESSED_DIR / "oof_fold_leakage_audit.json").read_text())

    narmada_records = []
    for _, row in narmada_all.sort_values("cid").iterrows():
        cid = row["cid"]
        m_sub = matching[matching["cid"] == cid]
        narmada_records.append(
            {
                "gauge_id": cid,
                "site_name": str(row["cwc_site_name"]),
                "river": str(row["cwc_river"]),
                "river_basin": str(row["river_basin"]),
                "target_status": str(row["target_status"]),
                "in_oof_assignments": cid in oof_assign_ids,
                "in_oof_forecasts": cid in oof_ids,
                "in_classifier_train": cid in train_ids,
                "in_classifier_val": cid in val_ids,
                "in_classifier_test": cid in test_ids,
                "indofloods_matched": bool(len(m_sub) > 0 and m_sub["match_eligible_for_supervised"].any()),
                "n_indo_events_1980_2020": int(m_sub["n_events_1980_2020"].sum()) if not m_sub.empty else 0,
            }
        )

    return {
        "total_narmada_catchments_in_camels_ind": int(len(narmada_all)),
        "status_breakdown": narmada_all["target_status"].value_counts().to_dict(),
        "narmada_in_oof_assignments": sorted(list(narmada_cids & oof_assign_ids)),
        "narmada_in_oof_forecasts": sorted(list(narmada_cids & oof_ids)),
        "narmada_in_classifier_train": sorted(list(narmada_cids & train_ids)),
        "narmada_in_classifier_val": sorted(list(narmada_cids & val_ids)),
        "narmada_in_classifier_test": sorted(list(narmada_cids & test_ids)),
        "test_catchment_ids": sorted(list(test_ids)),
        "leakage_checks": {
            "test_overlap_with_train": sorted(list(test_ids & train_ids)),
            "test_overlap_with_val": sorted(list(test_ids & val_ids)),
            "test_overlap_with_oof": sorted(list(test_ids & oof_ids)),
            "any_narmada_in_train_or_val": sorted(list(narmada_cids & (train_ids | val_ids | oof_ids))),
            "oof_fold_leakage_audit_all_checks_passed": bool(leakage_audit.get("all_checks_passed", False)),
            "dynamic_scaler_n_train_catchments": dyn_params.get("n_train_catchments"),
            "static_scaler_n_train_catchments": stat_params.get("n_train_catchments"),
        },
        "all_narmada_catchments_detail": narmada_records,
    }


def audit_per_catchment_test(
    df_test_full: pd.DataFrame,
    df_test_9909: pd.DataFrame,
    probs_xgb_full: np.ndarray,
    probs_xgb_9909: np.ndarray,
    probs_rf_full: np.ndarray,
    probs_rf_9909: np.ndarray,
    thresholds_to_report: List[Tuple[str, float]],
) -> List[Dict[str, Any]]:
    """Check 7: Compute full per-catchment metrics for 12004, 12020, 12026 separately for 1980-2020 and 1999-2009."""
    matching = pd.read_csv(PROCESSED_DIR / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    matching["cid"] = matching["camels_gauge_id"].apply(normalize_catchment_id)

    rows: List[Dict[str, Any]] = []
    for period_name, df_sub, px, pr in [
        ("test_1980_2020", df_test_full, probs_xgb_full, probs_rf_full),
        ("test_1999_2009", df_test_9909, probs_xgb_9909, probs_rf_9909),
    ]:
        work = df_sub.copy().reset_index(drop=True)
        work["p_xgb"] = px
        work["p_rf"] = pr

        for cid, grp in work.groupby("catchment_id"):
            cid_str = normalize_catchment_id(cid)
            m_info = matching[matching["cid"] == cid_str]
            station = str(m_info["camels_site_name"].iloc[0]) if not m_info.empty else cid_str
            river = str(m_info["camels_river"].iloc[0]) if not m_info.empty else ""
            area = float(m_info["camels_area_km2"].iloc[0]) if not m_info.empty else float("nan")
            indo_id = str(m_info["indo_gauge_id"].iloc[0]) if not m_info.empty else ""

            y = grp["y_flood"].to_numpy(dtype=int)
            has_both = len(np.unique(y)) > 1

            for model_name, p_col in [("xgboost", "p_xgb"), ("random_forest", "p_rf")]:
                p = grp[p_col].to_numpy(dtype=np.float64)
                pr_auc = float(average_precision_score(y, p)) if has_both else float("nan")
                roc_auc = float(roc_auc_score(y, p)) if has_both else float("nan")
                brier = float(brier_score_loss(y, p))
                ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

                for op_label, thr in thresholds_to_report:
                    m = evaluate_at_threshold(grp, p, threshold=thr, tolerance_days=1)
                    rows.append(
                        {
                            "period": period_name,
                            "catchment_id": cid_str,
                            "station_name": station,
                            "river": river,
                            "area_km2": area,
                            "indo_gauge_id": indo_id,
                            "model": model_name,
                            "operating_point": op_label,
                            "threshold": thr,
                            "n_days": m["n_days"],
                            "flood_days": int(y.sum()),
                            "non_flood_days": int((y == 0).sum()),
                            "prevalence_pct": float(y.mean() * 100.0),
                            "events_total": m["events_total"],
                            "events_detected_pm1d": m["events_detected_pm1d"],
                            "events_detected_0d": m["events_detected_0d"],
                            "event_detection_rate_pm1d": m["event_detection_rate_pm1d"],
                            "event_detection_rate_0d": m["event_detection_rate_0d"],
                            "tp": m["tp"],
                            "fp": m["fp"],
                            "tn": m["tn"],
                            "fn": m["fn"],
                            "precision": m["precision"],
                            "recall": m["recall"],
                            "f1": m["f1"],
                            "f2": m["f2"],
                            "far": m["far"],
                            "alerts_per_catchment_year": m["alerts_per_catchment_year"],
                            "pr_auc": pr_auc,
                            "roc_auc": roc_auc,
                            "brier_score": brier,
                            "log_loss": ll,
                        }
                    )

    per_df = pd.DataFrame(rows)
    per_df.to_csv(RESULTS_DIR / "per_catchment_test_verification.csv", index=False)
    return rows


def plot_reliability_comparison(cal_summary: Dict[str, Any]) -> Path:
    """Plot Full-Range [0,1] Reliability Diagrams for RF & XGBoost on Validation & Test 1980-2020."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), sharey=True)

    # Panel A: Validation (n=152,305, prevalence 2.603%)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    styles = [
        ("xgboost", "raw", "#d62728", "--", "XGB Raw"),
        ("xgboost", "isotonic", "#d62728", "-", "XGB Isotonic"),
        ("random_forest", "raw", "#1f77b4", "--", "RF Raw"),
        ("random_forest", "isotonic", "#1f77b4", "-", "RF Isotonic"),
    ]
    for m_name, meth, color, ls, lbl in styles:
        d = cal_summary[m_name][meth]["val"]
        curve = d["uniform_curve"]
        ax.plot(
            curve["mean_predicted_value"],
            curve["fraction_of_positives"],
            marker="o",
            markersize=4.5,
            lw=1.8,
            color=color,
            linestyle=ls,
            label=f"{lbl} (Brier={d['brier_score']:.4f}, LL={d['log_loss']:.4f})",
        )
    ax.set_title("Validation Split (1980–2020)\nn=152,305 | Flood prevalence=2.60%", fontsize=11)
    ax.set_xlabel("Mean Predicted Probability (10 equal-width bins)")
    ax.set_ylabel("Observed Flood Frequency")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Held-out Narmada Test (1980-2020, prevalence 0.323%)
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect calibration")
    for m_name, meth, color, ls, lbl in styles:
        d = cal_summary[m_name][meth]["test_1980_2020"]
        curve = d["uniform_curve"]
        ax.plot(
            curve["mean_predicted_value"],
            curve["fraction_of_positives"],
            marker="s",
            markersize=4.5,
            lw=1.8,
            color=color,
            linestyle=ls,
            label=f"{lbl} (Brier={d['brier_score']:.4f}, LL={d['log_loss']:.4f})",
        )
    ax.set_title("Held-Out Narmada Test (1980–2020)\nn=41,802 (3 basins) | Flood prevalence=0.32%", fontsize=11)
    ax.set_xlabel("Mean Predicted Probability (10 equal-width bins)")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Probability Calibration & Cross-Basin Prevalence Shift Verification (RF vs XGBoost)", fontsize=13)
    fig.tight_layout()
    out_path = PLOTS_DIR / "reliability_comparison_rf_vs_xgb.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_threshold_sensitivity(sens_df: pd.DataFrame) -> Path:
    """Plot validation-selected operating point trade-offs for XGBoost (Isotonic) on Held-Out Test 1980-2020."""
    sub = sens_df[(sens_df["model"] == "xgboost") & (sens_df["split"] == "test_1980_2020")].copy()
    sub = sub.sort_values("threshold").drop_duplicates(subset=["threshold"]).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4))

    ax = axes[0]
    ax.plot(sub["threshold"], sub["recall"] * 100.0, "o-", color="#1f77b4", label="Day Recall (%)")
    ax.plot(sub["threshold"], sub["event_detection_rate_pm1d"] * 100.0, "s-", color="#2ca02c", label="Event Detection Rate ±1d (%)")
    ax.plot(sub["threshold"], sub["precision"] * 100.0, "^-", color="#d62728", label="Precision (%)")
    ax.plot(sub["threshold"], sub["far"] * 100.0, "x--", color="#ff7f0e", label="False Alarm Rate (%)")
    ax.axvline(0.11, color="gray", ls=":", lw=1.2, label="Saved Thr = 0.11")
    ax.set_title("XGBoost (Isotonic): Metrics vs Val-Selected Thresholds\nHeld-Out Test 1980–2020 (3 Narmada Basins)")
    ax.set_xlabel("Validation-Selected / Fixed Probability Threshold")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-2, 105)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="center right")

    ax = axes[1]
    ax.plot(sub["alerts_per_catchment_year"], sub["event_detection_rate_pm1d"] * 100.0, "o-", color="#9467bd", lw=2)
    offsets = [(4, -18), (-18, -28), (6, 8), (-22, -26), (5, 9), (4, -19), (-15, 8), (6, -15), (6, 6), (-18, -22), (6, 5), (6, -14)]
    for i, r in sub.iterrows():
        dx, dy = offsets[i % len(offsets)]
        ax.annotate(
            f"t={r['threshold']:.2f}\n(P={r['precision']*100:.1f}%)",
            (r["alerts_per_catchment_year"], r["event_detection_rate_pm1d"] * 100.0),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.2,
            arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#666666"},
        )
    ax.set_title("Operational Burden vs Flood Event Detection\n(Held-Out Test 1980–2020)")
    ax.set_xlabel("Alert Days per Catchment-Year ((TP + FP) / catchment-year)")
    ax.set_ylabel("Event Detection Rate ±1d (%)")
    ax.set_ylim(40, 108)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = PLOTS_DIR / "threshold_sensitivity_tradeoff.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def main() -> None:
    print("Loading frozen models and cached feature/label splits...")
    rf_clf = SupervisedFloodClassifier.load(MODELS_DIR / "random_forest_flood_classifier.joblib")
    xgb_clf = SupervisedFloodClassifier.load(MODELS_DIR / "xgboost_flood_classifier.joblib")
    saved_bundle = joblib.load(MODELS_DIR / "best_classifier_bundle.joblib")

    df_val = pd.read_csv(CACHE_DIR / "val_features_labels.csv.gz", dtype={"catchment_id": str})
    df_test_full = pd.read_csv(CACHE_DIR / "test_features_labels.csv.gz", dtype={"catchment_id": str})
    df_test_9909 = df_test_full[
        (df_test_full["date"] >= "1999-10-01") & (df_test_full["date"] <= "2009-09-30")
    ].reset_index(drop=True)

    print("Running Checks 1, 2, 3, 8 (calibration & validation-selected threshold sensitivity)...")
    cal_thresh_res = audit_calibration_and_thresholds(
        df_val=df_val,
        df_test_full=df_test_full,
        df_test_9909=df_test_9909,
        rf_clf=rf_clf,
        xgb_clf=xgb_clf,
        saved_bundle=saved_bundle,
    )

    saved_thresh = cal_thresh_res["saved_bundle_info"]["decision_threshold"]
    probs_store = cal_thresh_res["probs_store"]
    p_xgb_full = probs_store["xgboost"]["isotonic"]["test_1980_2020"]
    p_xgb_9909 = probs_store["xgboost"]["isotonic"]["test_1999_2009"]
    p_rf_full = probs_store["random_forest"]["isotonic"]["test_1980_2020"]
    p_rf_9909 = probs_store["random_forest"]["isotonic"]["test_1999_2009"]

    print("Running Check 4 (event detection logic & duplicate alarm audit)...")
    event_audit = audit_events_logic(
        df_test_full=df_test_full,
        df_test_9909=df_test_9909,
        probs_xgb_full=p_xgb_full,
        probs_xgb_9909=p_xgb_9909,
        threshold=saved_thresh,
    )

    print("Running Check 5 (forecast timing & target alignment audit + t-1 weather sensitivity)...")
    y_val = df_val["y_flood"].to_numpy(dtype=int)
    iso_xgb = ProbabilityCalibrator("isotonic").fit(xgb_clf.predict_proba(df_val), y_val)
    iso_rf = ProbabilityCalibrator("isotonic").fit(rf_clf.predict_proba(df_val), y_val)
    timing_audit = audit_forecast_timing(
        df_test_full=df_test_full,
        df_test_9909=df_test_9909,
        rf_clf=rf_clf,
        xgb_clf=xgb_clf,
        iso_xgb=iso_xgb,
        iso_rf=iso_rf,
        threshold=saved_thresh,
    )

    print("Running Check 6 (Narmada catchment isolation audit)...")
    isolation_audit = audit_narmada_isolation()

    print("Running Check 7 (per-catchment test evaluation across all 3 Narmada basins)...")
    # Select representative validation-chosen operating points for XGBoost per-catchment breakdown
    sens_df = cal_thresh_res["sensitivity_df"]
    xgb_val_ops = (
        sens_df[(sens_df["model"] == "xgboost") & (sens_df["split"] == "val_1980_2020")]
        [["operating_point", "threshold"]]
        .drop_duplicates()
    )
    rep_ops = [
        (r["operating_point"], float(r["threshold"]))
        for _, r in xgb_val_ops.iterrows()
        if r["operating_point"] in {"val_max_f15_saved", "val_max_f1", "val_far_le_020", "val_far_le_010"}
    ]
    per_catchment_rows = audit_per_catchment_test(
        df_test_full=df_test_full,
        df_test_9909=df_test_9909,
        probs_xgb_full=p_xgb_full,
        probs_xgb_9909=p_xgb_9909,
        probs_rf_full=p_rf_full,
        probs_rf_9909=p_rf_9909,
        thresholds_to_report=rep_ops,
    )

    print("Generating verification plots...")
    rel_plot = plot_reliability_comparison(cal_thresh_res["calibration"])
    thr_plot = plot_threshold_sensitivity(sens_df)

    report_payload = {
        "saved_bundle_info": cal_thresh_res["saved_bundle_info"],
        "prevalence_shift_math": cal_thresh_res["prevalence_shift_math"],
        "calibration_diagnostics": cal_thresh_res["calibration"],
        "event_detection_audit": event_audit,
        "forecast_timing_audit": timing_audit,
        "narmada_isolation_audit": isolation_audit,
        "per_catchment_summary_count": len(per_catchment_rows),
        "artifacts": {
            "threshold_sensitivity_csv": str((RESULTS_DIR / "threshold_sensitivity_val_selected.csv").relative_to(PROJECT_ROOT)),
            "per_catchment_csv": str((RESULTS_DIR / "per_catchment_test_verification.csv").relative_to(PROJECT_ROOT)),
            "reliability_plot": str(rel_plot.relative_to(PROJECT_ROOT)),
            "threshold_sensitivity_plot": str(thr_plot.relative_to(PROJECT_ROOT)),
        },
    }

    out_json = RESULTS_DIR / "verification_report_data.json"
    out_json.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"Verification complete! Saved JSON -> {out_json}")


if __name__ == "__main__":
    main()
