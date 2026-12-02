"""
Track A: Evaluate Threshold-Based Flood-Risk Classification.

Evaluates Track A point-ratio (Q50 / threshold) and uncertainty-interval ([Q10, Q90])
risk assignments against independent observed threshold exceedance on the 37 held-out
test catchments (1999-10-01 to 2009-09-30), plus Q95 sensitivity comparison.

Explicit Scientific Caveats:
- Thresholds are retrospective pre-1999 statistical high-flow proxies (Q98 / Q95),
  NOT official CWC danger levels and NOT available in zero-observation ungauged basins.
- Catchments with insufficient pre-1999 observations (< 365 days) have UNKNOWN
  threshold/risk and are excluded from binary/3-class accuracy scoring (reported separately).
- Five operational ungauged demo catchments have no ground truth and are never scored here.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score,
    precision_recall_curve,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.flood_risk.thresholds import (
    load_flood_thresholds,
    build_preperiod_statistical_thresholds,
    normalize_catchment_id,
)
from src.flood_risk.risk_classifier import (
    RiskBoundaries,
    classify_predictions_dataframe,
)


def compute_classification_metrics(
    y_true_bin: np.ndarray,
    y_pred_bin: np.ndarray,
    scores: np.ndarray,
    y_true_3cls: np.ndarray,
    y_pred_3cls: np.ndarray,
) -> Dict[str, Any]:
    """Compute binary HIGH_RISK metrics, PR-AUC, false alarm rate, and 3-class Macro F1."""
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    valid_scores = np.isfinite(scores)
    pr_auc = (
        float(average_precision_score(y_true_bin[valid_scores], scores[valid_scores]))
        if valid_scores.any() and len(np.unique(y_true_bin[valid_scores])) > 1
        else float("nan")
    )

    labels_3 = ["NORMAL", "ALERT", "HIGH_RISK"]
    cm_3 = confusion_matrix(y_true_3cls, y_pred_3cls, labels=labels_3)

    return {
        "n_evaluated_days": int(len(y_true_bin)),
        "n_true_high_risk_days": int(y_true_bin.sum()),
        "positive_rate_pct": float(y_true_bin.mean() * 100.0),
        "binary_high_risk": {
            "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
            "precision": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
            "recall_high_risk": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
            "f1_high_risk": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
            "false_alarm_rate": far,
            "pr_auc": pr_auc,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        },
        "three_class": {
            "accuracy": float(accuracy_score(y_true_3cls, y_pred_3cls)),
            "macro_f1": float(f1_score(y_true_3cls, y_pred_3cls, labels=labels_3, average="macro", zero_division=0)),
            "labels": labels_3,
            "confusion_matrix": cm_3.tolist(),
        },
    }


def plot_confusion_matrix_3cls(cm: np.ndarray, labels: list[str], title: str, save_path: Path) -> None:
    """Save 3-class confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2), dpi=150)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="Observed Reference Category",
        xlabel="Predicted Track A Category",
    )
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9.5,
            )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)


def evaluate_rule_variant(
    df_preds: pd.DataFrame,
    thresholds_df: pd.DataFrame,
    boundaries: RiskBoundaries,
    pred_col_mode: str = "point",
) -> tuple[Dict[str, Any], pd.DataFrame]:
    """Evaluate either point-ratio or uncertainty-interval Track A rules against observed y_true."""
    risk_df = classify_predictions_dataframe(
        predictions_df=df_preds,
        thresholds_df=thresholds_df,
        boundaries=boundaries,
        id_col="gauge_id",
        date_col="date",
        discharge_col="q50",
        lower_col="q10",
        upper_col="q90",
    )

    obs_work = df_preds[["gauge_id", "date", "y_true"]].copy()
    obs_work["catchment_id"] = obs_work["gauge_id"].map(normalize_catchment_id)
    obs_work["date"] = pd.to_datetime(obs_work["date"]).dt.strftime("%Y-%m-%d")

    merged = risk_df.merge(obs_work[["catchment_id", "date", "y_true"]], on=["catchment_id", "date"], how="left")
    pred_cat_col = "risk_category" if pred_col_mode == "point" else "uncertainty_risk_category"

    valid_eval = (
        merged["y_true"].notna()
        & merged["flood_threshold"].notna()
        & (merged[pred_cat_col] != "UNKNOWN")
    )
    ev = merged[valid_eval].copy()

    obs_ratio = ev["y_true"].to_numpy() / ev["flood_threshold"].to_numpy()
    y_true_bin = (obs_ratio >= boundaries.high_risk_ratio).astype(int)
    y_true_3cls = np.where(
        obs_ratio < boundaries.alert_ratio,
        "NORMAL",
        np.where(obs_ratio < boundaries.high_risk_ratio, "ALERT", "HIGH_RISK"),
    )

    y_pred_3cls = ev[pred_cat_col].to_numpy()
    y_pred_bin = (y_pred_3cls == "HIGH_RISK").astype(int)
    scores = ev["risk_ratio"].to_numpy()

    overall = compute_classification_metrics(y_true_bin, y_pred_bin, scores, y_true_3cls, y_pred_3cls)
    overall["unknown_rows_total"] = int((merged[pred_cat_col] == "UNKNOWN").sum())
    overall["missing_y_true_rows"] = int(merged["y_true"].isna().sum())

    # Per-catchment summary
    per_basin = []
    for cid, grp in ev.groupby("catchment_id"):
        g_ratio = grp["y_true"].to_numpy() / grp["flood_threshold"].to_numpy()
        g_t_bin = (g_ratio >= boundaries.high_risk_ratio).astype(int)
        g_p_bin = (grp[pred_cat_col].to_numpy() == "HIGH_RISK").astype(int)
        tn, fp, fn, tp = confusion_matrix(g_t_bin, g_p_bin, labels=[0, 1]).ravel()
        per_basin.append({
            "catchment_id": cid,
            "flood_threshold_m3s": float(grp["flood_threshold"].iloc[0]),
            "n_eval_days": int(len(grp)),
            "true_high_risk_days": int(g_t_bin.sum()),
            "pred_high_risk_days": int(g_p_bin.sum()),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision_high_risk": float(precision_score(g_t_bin, g_p_bin, zero_division=0)),
            "recall_high_risk": float(recall_score(g_t_bin, g_p_bin, zero_division=0)),
            "f1_high_risk": float(f1_score(g_t_bin, g_p_bin, zero_division=0)),
        })

    return overall, pd.DataFrame(per_basin)


def main() -> None:
    print("=" * 80)
    print("TRACK A: EVALUATING THRESHOLD-BASED FLOOD-RISK BASELINE")
    print("=" * 80)

    pred_file = REPO_ROOT / "results" / "quantile" / "quantile_test_predictions.csv.gz"
    hist_obs_file = REPO_ROOT / "results" / "baseline" / "xgboost_test_predictions.csv.gz"
    thresh_q98_file = REPO_ROOT / "data" / "processed" / "flood_thresholds.csv"

    df_preds = pd.read_csv(pred_file)
    df_preds["gauge_id"] = df_preds["gauge_id"].map(normalize_catchment_id)

    thresh_q98 = load_flood_thresholds(thresh_q98_file)
    df_hist = pd.read_csv(hist_obs_file, usecols=["date", "gauge_id", "y_true"])
    test_ids = sorted(thresh_q98["catchment_id"].unique().tolist())
    thresh_q95 = build_preperiod_statistical_thresholds(
        obs_df=df_hist,
        catchment_ids=test_ids,
        quantile=0.95,
        cutoff_date="1999-10-01",
        min_valid_days=365,
    )

    boundaries = RiskBoundaries(alert_ratio=0.70, high_risk_ratio=1.00)

    q98_point, q98_per_basin = evaluate_rule_variant(df_preds, thresh_q98, boundaries, "point")
    q98_interval, _ = evaluate_rule_variant(df_preds, thresh_q98, boundaries, "uncertainty")
    q95_point, _ = evaluate_rule_variant(df_preds, thresh_q95, boundaries, "point")

    summary = {
        "track": "Track A (Retrospective Pre-1999 Statistical Proxy Threshold Baseline)",
        "evaluation_period": "1999-10-01 to 2009-09-30",
        "disclaimer": (
            "Thresholds are statistical Q98/Q95 proxies computed from pre-1999 observed "
            "discharge on the test catchments. They are NOT official CWC thresholds and "
            "cannot be computed directly on zero-observation ungauged basins."
        ),
        "boundaries": {"alert_ratio": boundaries.alert_ratio, "high_risk_ratio": boundaries.high_risk_ratio},
        "catchments_total": 37,
        "catchments_with_valid_pre1999_threshold": int(thresh_q98["threshold_value"].notna().sum()),
        "catchments_unknown_threshold": int(thresh_q98["threshold_value"].isna().sum()),
        "q98_point_rule": q98_point,
        "q98_uncertainty_interval_rule": q98_interval,
        "q95_point_rule_sensitivity": q95_point,
    }

    res_dir = REPO_ROOT / "results" / "flood_risk"
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "risk_evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    q98_per_basin.to_csv(res_dir / "per_catchment_risk_metrics_q98.csv", index=False)

    cm = np.array(q98_point["three_class"]["confusion_matrix"])
    plot_confusion_matrix_3cls(
        cm,
        q98_point["three_class"]["labels"],
        "Track A (Q98 Proxy, Point Q50 Rule) — 3-Class Confusion Matrix",
        res_dir / "plots" / "confusion_matrix_q98.png",
    )

    print(f"Evaluated on {q98_point['n_evaluated_days']:,} days across {len(q98_per_basin)} catchments with valid pre-1999 Q98.")
    print(f"Q98 Point HIGH_RISK -> Precision: {q98_point['binary_high_risk']['precision']:.3f}, "
          f"Recall: {q98_point['binary_high_risk']['recall_high_risk']:.3f}, "
          f"F1: {q98_point['binary_high_risk']['f1_high_risk']:.3f}, "
          f"PR-AUC: {q98_point['binary_high_risk']['pr_auc']:.3f}, "
          f"FAR: {q98_point['binary_high_risk']['false_alarm_rate']:.4f}")
    print(f"Q98 Uncertainty Interval HIGH_RISK (Q10>=T) -> Precision: {q98_interval['binary_high_risk']['precision']:.3f}, "
          f"Recall: {q98_interval['binary_high_risk']['recall_high_risk']:.3f}, "
          f"F1: {q98_interval['binary_high_risk']['f1_high_risk']:.3f}")
    print(f"Q95 Sensitivity Point HIGH_RISK -> Precision: {q95_point['binary_high_risk']['precision']:.3f}, "
          f"Recall: {q95_point['binary_high_risk']['recall_high_risk']:.3f}, "
          f"F1: {q95_point['binary_high_risk']['f1_high_risk']:.3f}, "
          f"PR-AUC: {q95_point['binary_high_risk']['pr_auc']:.3f}")


if __name__ == "__main__":
    main()
