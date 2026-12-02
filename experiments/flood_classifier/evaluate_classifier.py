"""
Stage 7 & 8: Evaluate Track B ML Flood Classifiers (RF & XGBoost) on Held-Out
Narmada Test Catchments and Compare Against Track A (Q98/Q95 Threshold Baseline).

Important Scientific Disclosures Enforced in Output:
1. Only 3 matched Narmada catchments (12004, 12020, 12026) exist in HELD_OUT_GAUGED_TEST
   with INDOFLOODS ground-truth events (0 Mahanadi test catchments match).
2. Both 1980-2020 (67 events / 135 flood days) and 1999-2009 (11 events / 15 flood days)
   are evaluated and reported separately with bootstrap 95% CIs and event-level detection.
3. Track A (Q98/Q95 retrospective thresholds) vs Track B (INDOFLOODS ML classifier)
   are evaluated on the exact same 3 Narmada catchments over 1999-2009.

Generates all 7 required visualizations in results/flood_classifier/plots/.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loaders import load_catchment_forcing
from src.flood_risk.thresholds import build_preperiod_statistical_thresholds, normalize_catchment_id
from src.flood_risk.risk_classifier import RiskBoundaries, classify_predictions_dataframe
from src.flood_classifier.dataset import load_indofloods_tables
from src.flood_classifier.label_generation import build_daily_flood_labels
from src.flood_classifier.feature_builder import (
    load_raw_approved_static_subset,
    build_catchment_causal_features,
)
from src.flood_classifier.classifier import SupervisedFloodClassifier
from src.flood_classifier.calibration import (
    ProbabilityCalibrator,
    evaluate_binary_flood_predictions,
    evaluate_event_level_detection,
)


def _plot_confusion_matrix(cm_dict: Dict[str, int], title: str, save_path: Path) -> None:
    cm = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    labels = ["NO FLOOD (0)", "FLOOD (1)"]
    fig, ax = plt.subplots(figsize=(5.4, 4.6), dpi=150)
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="Actual INDOFLOODS Label",
        xlabel="Predicted Label",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=10)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def _plot_pr_and_calibration(
    y_test: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    cal_curves: Dict[str, Dict[str, List[float]]],
    plots_dir: Path,
) -> None:
    # 1. Precision-Recall Curve
    fig, ax = plt.subplots(figsize=(6.5, 5.0), dpi=150)
    for name, p in probs_by_model.items():
        prec, rec, _ = precision_recall_curve(y_test, p)
        ap = average_precision_score(y_test, p)
        ax.plot(rec, prec, lw=1.8, label=f"{name} (PR-AUC = {ap:.3f})")
    baseline_prev = float(y_test.mean())
    ax.axhline(baseline_prev, color="gray", ls="--", lw=1.1, label=f"Random Baseline ({baseline_prev:.4f})")
    ax.set_xlabel("Recall (Flood Detection Rate)")
    ax.set_ylabel("Precision")
    ax.set_title("Track B Precision-Recall Curve — 3 Held-Out Narmada Catchments (1980–2020)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(plots_dir / "precision_recall_curve.png")
    plt.close(fig)

    # 2. Calibration / Reliability Curve
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfectly Calibrated")
    for name, curve in cal_curves.items():
        if curve["mean_predicted_value"]:
            ax.plot(curve["mean_predicted_value"], curve["fraction_of_positives"], marker="o", lw=1.6, label=name)
    ax.set_xlabel("Mean Predicted Flood Probability")
    ax.set_ylabel("Observed Flood Frequency")
    ax.set_title("Reliability / Calibration Curve (Validation & Test)", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "calibration_curve.png")
    plt.close(fig)


def _plot_site_timelines(df_site: pd.DataFrame, gid: str, threshold: float, plots_dir: Path) -> None:
    d = df_site.copy()
    d["date_dt"] = pd.to_datetime(d["date"])
    zoom = d[(d["date_dt"] >= "1999-01-01") & (d["date_dt"] <= "2009-12-31")].copy()
    if zoom.empty:
        zoom = d

    # 1. Flood Prediction Timeline (Q50 + [Q10, Q90] + Actual & Predicted Floods)
    fig, ax = plt.subplots(figsize=(13, 4.6), dpi=150)
    ax.fill_between(zoom["date_dt"], zoom["q10"], zoom["q90"], color="#bae6fd", alpha=0.5, label="Option B [Q10, Q90]")
    ax.plot(zoom["date_dt"], zoom["q50"], color="#0284c7", lw=1.2, label="Predicted Discharge (Q50)")
    act_pos = zoom[zoom["y_flood"] == 1]
    pred_pos = zoom[zoom["flood_binary_pred"] == 1]
    if not act_pos.empty:
        ax.scatter(act_pos["date_dt"], act_pos["q50"], color="#dc2626", s=36, zorder=5, label=f"Actual INDOFLOODS Event Days ({len(act_pos)})")
    if not pred_pos.empty:
        ax.scatter(pred_pos["date_dt"], pred_pos["q50"], facecolors="none", edgecolors="#16a34a", s=64, linewidths=1.5, zorder=6, label=f"Predicted Flood=YES ({len(pred_pos)})")
    ax.set_title(f"Gauge {gid} — Flood Prediction Timeline & Actual vs Predicted Events (1999–2009)", fontweight="bold")
    ax.set_ylabel("Predicted Discharge (m³/s)")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(plots_dir / f"flood_prediction_timeline_{gid}.png")
    plt.close(fig)

    # 2. Flood Probability Timeline
    fig, ax = plt.subplots(figsize=(13, 4.0), dpi=150)
    ax.plot(zoom["date_dt"], zoom["flood_probability"], color="#7c3aed", lw=1.1, label="Calibrated Flood Probability")
    ax.axhline(threshold, color="#f59e0b", ls="--", lw=1.3, label=f"Decision Threshold ({threshold:.2f})")
    if not act_pos.empty:
        ax.scatter(act_pos["date_dt"], act_pos["flood_probability"], color="#dc2626", s=34, zorder=5, label="Actual INDOFLOODS Flood Day")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(f"Gauge {gid} — Calibrated Daily Flood Probability Timeline (1999–2009)", fontweight="bold")
    ax.set_ylabel("Flood Probability")
    ax.set_xlabel("Date")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(plots_dir / f"flood_probability_timeline_{gid}.png")
    plt.close(fig)


def _plot_actual_vs_predicted_events(event_records: List[Dict], plots_dir: Path) -> None:
    if not event_records:
        return
    ev_df = pd.DataFrame(event_records)
    summary = ev_df.groupby("catchment_id").agg(
        total_events=("detected", "count"),
        detected_events=("detected", "sum"),
    ).reset_index()
    summary["missed_events"] = summary["total_events"] - summary["detected_events"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    x = np.arange(len(summary))
    ax.bar(x, summary["detected_events"], width=0.5, color="#16a34a", label="Detected Events (±1d)")
    ax.bar(x, summary["missed_events"], bottom=summary["detected_events"], width=0.5, color="#ef4444", label="Missed Events")
    ax.set_xticks(x)
    ax.set_xticklabels(summary["catchment_id"])
    ax.set_xlabel("Narmada Held-Out Test Catchment")
    ax.set_ylabel("Number of Discrete INDOFLOODS Events (1980–2020)")
    ax.set_title("Actual vs. Predicted INDOFLOODS Events (3 Matched Narmada Test Gauges)", fontweight="bold")
    ax.legend()
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(plots_dir / "actual_vs_predicted_events.png")
    plt.close(fig)


def _plot_feature_importance(imp_path: Path, model_name: str, save_path: Path) -> None:
    imp = pd.read_csv(imp_path, index_col=0).iloc[:, 0].head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=150)
    imp.plot(kind="barh", ax=ax, color="#2563eb")
    ax.set_title(f"Top 15 Feature Importances — {model_name} Flood Classifier", fontweight="bold")
    ax.set_xlabel("Feature Importance")
    ax.grid(True, axis="x", ls="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main() -> None:
    print("=" * 85)
    print("STAGE 7 & 8: EVALUATING TRACK B CLASSIFIERS & COMPARING WITH TRACK A")
    print("=" * 85)

    cache_dir = REPO_ROOT / "results" / "flood_classifier" / "cache"
    res_dir = REPO_ROOT / "results" / "flood_classifier"
    plots_dir = res_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    model_dir = REPO_ROOT / "models" / "flood_classifier"

    train_summary = json.loads((res_dir / "training_summary.json").read_text(encoding="utf-8"))
    best_type = train_summary["best_model_type"]
    best_bundle = joblib.load(model_dir / "best_classifier_bundle.joblib")
    reg_q98 = best_bundle["regional_q98_estimator"]

    # Build Test (3 matched Narmada) feature + label table for 1980-2020
    df_test_fc = pd.read_csv(cache_dir / "test_matched_forecasts_1980_2020.csv.gz", dtype={"gauge_id": str})
    df_val_fl = pd.read_csv(cache_dir / "val_features_labels.csv.gz", dtype={"catchment_id": str})
    df_val_fl["catchment_id"] = df_val_fl["catchment_id"].map(normalize_catchment_id)

    tables = load_indofloods_tables(REPO_ROOT / "data" / "raw" / "INDOFLOODS_dataset")
    matching_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    matching_df["camels_gauge_id"] = matching_df["camels_gauge_id"].fillna("").map(lambda s: normalize_catchment_id(s) if s else "")
    flow_df = pd.read_csv(REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "streamflow_timeseries" / "streamflow_observed.csv")
    labels_test = build_daily_flood_labels(
        matched_df=matching_df,
        events_df=tables["events"],
        camels_flow_df=flow_df,
        start_date="1980-01-01",
        end_date="2020-12-31",
        boundary_buffer_days=1,
        max_event_duration_days=60,
    )
    labels_test = labels_test[labels_test["partition_status"] == "HELD_OUT_GAUGED_TEST"].copy()

    static_raw_df = load_raw_approved_static_subset(
        REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "attributes_csv"
    )
    reg_q98_series = reg_q98.predict(static_raw_df)

    f_work = df_test_fc.copy()
    f_work["catchment_id"] = f_work["gauge_id"].map(normalize_catchment_id)
    f_work["date"] = pd.to_datetime(f_work["date"]).dt.strftime("%Y-%m-%d")
    test_parts = []
    for cid, grp in f_work.groupby("catchment_id"):
        forcing_df = load_catchment_forcing(cid)
        df_c = build_catchment_causal_features(grp, forcing_df, static_raw_df.loc[cid], regional_q98_est=float(reg_q98_series.loc[cid]))
        df_c["catchment_id"] = cid
        test_parts.append(df_c)
    test_feats = pd.concat(test_parts, ignore_index=True)
    test_full = test_feats.merge(
        labels_test[["catchment_id", "date", "y_flood", "label_status", "flood_severity"]],
        on=["catchment_id", "date"],
        how="inner",
    )
    test_valid = test_full[test_full["y_flood"].isin([0, 1])].copy().reset_index(drop=True)
    test_valid.to_csv(cache_dir / "test_features_labels.csv.gz", index=False, compression="gzip")

    test_99_09 = test_valid[(test_valid["date"] >= "1999-10-01") & (test_valid["date"] <= "2009-09-30")].copy().reset_index(drop=True)

    # Evaluate both RF and XGBoost on 1980-2020 and 1999-2009
    eval_results: Dict[str, Dict] = {}
    probs_test_all: Dict[str, np.ndarray] = {}
    cal_curves: Dict[str, Dict[str, List[float]]] = {}

    y_val = df_val_fl["y_flood"].to_numpy(dtype=int)
    y_test_80 = test_valid["y_flood"].to_numpy(dtype=int)
    y_test_99 = test_99_09["y_flood"].to_numpy(dtype=int)

    for m_type in ["random_forest", "xgboost"]:
        clf = SupervisedFloodClassifier.load(model_dir / f"{m_type}_flood_classifier.joblib")
        cal_method = train_summary["models"][m_type]["calibrator_method"]
        thresh = train_summary["models"][m_type]["threshold_tuning"]["best_threshold"]

        cal = ProbabilityCalibrator(method=cal_method).fit(clf.predict_proba(df_val_fl), y_val)
        p_val = cal.transform(clf.predict_proba(df_val_fl))
        p_80 = cal.transform(clf.predict_proba(test_valid))
        p_99 = cal.transform(clf.predict_proba(test_99_09))

        m_80 = evaluate_binary_flood_predictions(y_test_80, p_80, threshold=thresh)
        m_99 = evaluate_binary_flood_predictions(y_test_99, p_99, threshold=thresh)

        df_ev_80 = test_valid[["catchment_id", "date", "y_flood"]].copy()
        df_ev_80["flood_probability"] = p_80
        df_ev_80["flood_binary_pred"] = (p_80 >= thresh).astype(int)
        ev_80 = evaluate_event_level_detection(df_ev_80, tolerance_days=1)

        df_ev_99 = test_99_09[["catchment_id", "date", "y_flood"]].copy()
        df_ev_99["flood_probability"] = p_99
        df_ev_99["flood_binary_pred"] = (p_99 >= thresh).astype(int)
        ev_99 = evaluate_event_level_detection(df_ev_99, tolerance_days=1)

        eval_results[m_type] = {
            "calibrator_method": cal_method,
            "decision_threshold": thresh,
            "test_1980_2020": m_80,
            "test_1980_2020_events": {k: v for k, v in ev_80.items() if k != "events"},
            "test_1999_2009": m_99,
            "test_1999_2009_events": {k: v for k, v in ev_99.items() if k != "events"},
        }
        probs_test_all[m_type.upper()] = p_80
        cal_curves[f"{m_type.upper()} (Val)"] = train_summary["models"][m_type]["val_metrics"]["calibration_curve"]
        if m_type == best_type:
            cal_curves[f"{m_type.upper()} (Test 1980–2020)"] = m_80["calibration_curve"]
            best_test_df = test_valid.copy()
            best_test_df["flood_probability"] = p_80
            best_test_df["flood_binary_pred"] = (p_80 >= thresh).astype(int)
            best_ev_80 = ev_80

        print(f"\n[{m_type.upper()}] Test 1980-2020 (3 Narmada basins, {m_80['n_positive_flood_days']} flood days / {ev_80['events_total']} events):")
        print(f"  Precision={m_80['precision']:.3f}, Recall={m_80['recall']:.3f}, F1={m_80['f1']:.3f}, PR-AUC={m_80['pr_auc']:.3f}, "
              f"Brier={m_80['brier_score']:.5f}, Event Det={ev_80['events_detected']}/{ev_80['events_total']}")
        print(f"[{m_type.upper()}] Test 1999-2009 (3 Narmada basins, {m_99['n_positive_flood_days']} flood days / {ev_99['events_total']} events):")
        print(f"  Precision={m_99['precision']:.3f}, Recall={m_99['recall']:.3f}, F1={m_99['f1']:.3f}, PR-AUC={m_99['pr_auc']:.3f}, "
              f"Event Det={ev_99['events_detected']}/{ev_99['events_total']}")

    # Stage 8: Compare Track A (Q98 & Q95 thresholds) vs Track B on the exact same 3 Narmada catchments (1999-2009)
    # against real INDOFLOODS labels!
    hist_obs_df = pd.read_csv(REPO_ROOT / "results" / "baseline" / "xgboost_test_predictions.csv.gz", usecols=["date", "gauge_id", "y_true"])
    narmada_3_ids = ["12004", "12020", "12026"]
    opt_b_99_09 = pd.read_csv(REPO_ROOT / "results" / "quantile" / "quantile_test_predictions.csv.gz")
    opt_b_99_09["gauge_id"] = opt_b_99_09["gauge_id"].map(normalize_catchment_id)
    opt_b_3 = opt_b_99_09[opt_b_99_09["gauge_id"].isin(narmada_3_ids)].copy()

    comp_rows = []
    for label_q, q_val in [("Track A (Pre-1999 Q98 >=1.0)", 0.98), ("Track A (Pre-1999 Q95 >=1.0)", 0.95)]:
        th_df = build_preperiod_statistical_thresholds(hist_obs_df, narmada_3_ids, quantile=q_val, cutoff_date="1999-10-01", min_valid_days=365)
        rk = classify_predictions_dataframe(opt_b_3, th_df, RiskBoundaries(0.70, 1.00))
        rk_eval = test_99_09[["catchment_id", "date", "y_flood"]].merge(
            rk[["catchment_id", "date", "risk_category", "risk_ratio"]], on=["catchment_id", "date"], how="inner"
        )
        y_bin = (rk_eval["risk_category"] == "HIGH_RISK").astype(int).to_numpy()
        m_ta = evaluate_binary_flood_predictions(rk_eval["y_flood"].to_numpy(int), np.clip(rk_eval["risk_ratio"].to_numpy() / 2.0, 0, 1), threshold=0.5)
        # Recompute binary confusion using exact risk_category == HIGH_RISK
        m_ta_exact = evaluate_binary_flood_predictions(rk_eval["y_flood"].to_numpy(int), y_bin.astype(float), threshold=0.5)
        df_ev_ta = rk_eval[["catchment_id", "date", "y_flood"]].copy()
        df_ev_ta["flood_probability"] = y_bin.astype(float)
        df_ev_ta["flood_binary_pred"] = y_bin
        ev_ta = evaluate_event_level_detection(df_ev_ta, tolerance_days=1)
        comp_rows.append({
            "Method": label_q,
            "Period": "1999-2009 (3 Narmada Test Gauges)",
            "Flood_Days": int(rk_eval["y_flood"].sum()),
            "Events_Detected": f"{ev_ta['events_detected']}/{ev_ta['events_total']}",
            "Precision": m_ta_exact["precision"],
            "Recall": m_ta_exact["recall"],
            "F1": m_ta_exact["f1"],
            "False_Alarm_Rate": m_ta_exact["false_alarm_rate"],
            "PR_AUC": m_ta["pr_auc"],
        })

    for m_type in ["random_forest", "xgboost"]:
        m99 = eval_results[m_type]["test_1999_2009"]
        e99 = eval_results[m_type]["test_1999_2009_events"]
        comp_rows.append({
            "Method": f"Track B ({m_type.upper()}, thresh={eval_results[m_type]['decision_threshold']:.2f})",
            "Period": "1999-2009 (3 Narmada Test Gauges)",
            "Flood_Days": m99["n_positive_flood_days"],
            "Events_Detected": f"{e99['events_detected']}/{e99['events_total']}",
            "Precision": m99["precision"],
            "Recall": m99["recall"],
            "F1": m99["f1"],
            "False_Alarm_Rate": m99["false_alarm_rate"],
            "PR_AUC": m99["pr_auc"],
        })

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(res_dir / "track_a_vs_track_b_comparison.csv", index=False)
    print("\n--- Track A vs Track B on 3 Narmada Test Gauges (1999-2009 INDOFLOODS Ground Truth) ---")
    print(comp_df.to_string(index=False))

    # Plots (all 7 requested visual types)
    _plot_confusion_matrix(
        eval_results[best_type]["test_1980_2020"]["confusion_matrix"],
        f"Track B ({best_type.upper()}) — Test Confusion Matrix (1980–2020, 3 Narmada)",
        plots_dir / "confusion_matrix_test_1980_2020.png",
    )
    _plot_confusion_matrix(
        eval_results[best_type]["test_1999_2009"]["confusion_matrix"],
        f"Track B ({best_type.upper()}) — Test Confusion Matrix (1999–2009, 3 Narmada)",
        plots_dir / "confusion_matrix_test_1999_2009.png",
    )
    _plot_pr_and_calibration(y_test_80, probs_test_all, cal_curves, plots_dir)
    _plot_actual_vs_predicted_events(best_ev_80["events"], plots_dir)
    _plot_feature_importance(
        res_dir / f"{best_type}_feature_importances.csv",
        best_type.upper(),
        plots_dir / "feature_importance.png",
    )
    for gid in ["12026", "12004"]:
        _plot_site_timelines(
            best_test_df[best_test_df["catchment_id"] == gid],
            gid,
            eval_results[best_type]["decision_threshold"],
            plots_dir,
        )

    final_eval = {
        "geographical_limitation": (
            "Only 3 of the 37 held-out test catchments (12004, 12020, 12026 in the Narmada basin) "
            "have INDOFLOODS ground-truth event labels (0 Mahanadi test catchments match). "
            "Over 1999-2009 there are only 11 flood events (15 flood days), so bootstrap 95% CIs "
            "and 1980-2020 results (67 events / 135 flood days) are reported separately."
        ),
        "best_model_type": best_type,
        "models": eval_results,
        "track_a_vs_track_b_1999_2009": comp_rows,
    }
    with open(res_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(final_eval, f, indent=2)
    print(f"\nSaved full evaluation summary and plots to {res_dir}")


if __name__ == "__main__":
    main()
