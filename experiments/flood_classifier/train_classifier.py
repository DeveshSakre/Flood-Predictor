"""
Stage 5 & 6: Train Random Forest & XGBoost Binary Flood Classifiers on OOF
Forecasts, Calibrate Probabilities, and Tune Decision Thresholds on Validation.

Strictly adheres to anti-leakage rules:
- Training features come from strictly fold-isolated 5-fold OOF forecasts (66 basins).
- RegionalQ98Estimator and feature median imputers are fitted ONLY on training basins.
- Probability calibration (Platt / Isotonic) and decision threshold tuning are
  performed strictly on the 14 matched HELD_OUT_GAUGED_VAL basins.
- Held-out test basins are NEVER touched during training, calibration, or tuning.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.reproducibility import set_seed
from src.data.loaders import load_catchment_forcing, load_split_catchment_ids
from src.flood_risk.thresholds import normalize_catchment_id
from src.flood_classifier.dataset import load_indofloods_tables
from src.flood_classifier.label_generation import build_daily_flood_labels
from src.flood_classifier.feature_builder import (
    RegionalQ98Estimator,
    load_raw_approved_static_subset,
    build_catchment_causal_features,
    get_classifier_feature_columns,
    assert_no_target_leakage,
)
from src.flood_classifier.classifier import SupervisedFloodClassifier
from src.flood_classifier.calibration import (
    select_best_calibrator,
    optimize_probability_threshold,
    evaluate_binary_flood_predictions,
)


def build_feature_label_table(
    forecasts_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    static_raw_df: pd.DataFrame,
    regional_q98_series: pd.Series,
) -> pd.DataFrame:
    """Assemble causal feature + verified label DataFrame (filtering to y_flood in {0, 1})."""
    f_work = forecasts_df.copy()
    f_work["catchment_id"] = f_work["gauge_id"].map(normalize_catchment_id)
    f_work["date"] = pd.to_datetime(f_work["date"]).dt.strftime("%Y-%m-%d")

    feat_parts: List[pd.DataFrame] = []
    for cid, grp in f_work.groupby("catchment_id"):
        forcing_df = load_catchment_forcing(cid)
        s_row = static_raw_df.loc[cid]
        q98_est = float(regional_q98_series.loc[cid]) if cid in regional_q98_series.index else None
        df_c = build_catchment_causal_features(grp, forcing_df, s_row, regional_q98_est=q98_est)
        df_c["catchment_id"] = cid
        feat_parts.append(df_c)

    feats = pd.concat(feat_parts, ignore_index=True)
    merged = feats.merge(
        labels_df[["catchment_id", "date", "y_flood", "label_status", "flood_severity"]],
        on=["catchment_id", "date"],
        how="inner",
    )
    valid = merged[merged["y_flood"].isin([0, 1])].copy().reset_index(drop=True)
    return valid


def main() -> None:
    t0 = time.time()
    set_seed(42)
    print("=" * 85)
    print("STAGE 5 & 6: TRAINING, CALIBRATING & TUNING TRACK B ML FLOOD CLASSIFIERS")
    print("=" * 85)

    cache_dir = REPO_ROOT / "results" / "flood_classifier" / "cache"
    res_dir = REPO_ROOT / "results" / "flood_classifier"
    model_dir = REPO_ROOT / "models" / "flood_classifier"
    res_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    oof_file = cache_dir / "oof_train_forecasts_1980_2020.csv.gz"
    val_file = cache_dir / "val_forecasts_1980_2020.csv.gz"
    assert oof_file.exists(), f"Run prepare_training_data.py first! Missing {oof_file}"
    assert val_file.exists(), f"Run prepare_training_data.py first! Missing {val_file}"

    df_oof_fc = pd.read_csv(oof_file, dtype={"gauge_id": str})
    df_val_fc = pd.read_csv(val_file, dtype={"gauge_id": str})

    # Load INDOFLOODS & build strict labels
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

    # Fit train-only RegionalQ98Estimator strictly on the 169 SOURCE_GAUGED_TRAIN catchments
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
    train_q98_series = pd.Series(train_q98_vals, dtype=float)

    reg_q98 = RegionalQ98Estimator(alpha=1.0).fit(static_raw_df.loc[train_ids_all], train_q98_series)
    regional_q98_all = reg_q98.predict(static_raw_df)
    joblib.dump(reg_q98, model_dir / "regional_q98_estimator.joblib")

    # Build train & val feature tables
    print("Building strictly causal feature tables for Train (OOF) and Validation...")
    train_df = build_feature_label_table(
        df_oof_fc,
        labels_df[labels_df["partition_status"] == "SOURCE_GAUGED_TRAIN"],
        static_raw_df,
        regional_q98_all,
    )
    val_df = build_feature_label_table(
        df_val_fc,
        labels_df[labels_df["partition_status"] == "HELD_OUT_GAUGED_VAL"],
        static_raw_df,
        regional_q98_all,
    )

    # Anti-leakage verification: zero catchment overlap between train and val
    assert set(train_df["catchment_id"]).isdisjoint(set(val_df["catchment_id"]))
    feature_cols = get_classifier_feature_columns(include_regional_ratio=True)
    assert_no_target_leakage(feature_cols)

    y_tr = train_df["y_flood"].to_numpy(dtype=int)
    y_val = val_df["y_flood"].to_numpy(dtype=int)
    print(f"Train OOF samples: {len(train_df):,} (Flood={int(y_tr.sum()):,}, Non-Flood={int((y_tr==0).sum()):,}, Prev={y_tr.mean()*100:.2f}%)")
    print(f"Val samples:       {len(val_df):,} (Flood={int(y_val.sum()):,}, Non-Flood={int((y_val==0).sum()):,}, Prev={y_val.mean()*100:.2f}%)")

    # Cache val feature table for evaluation script
    train_df.to_csv(cache_dir / "train_features_labels.csv.gz", index=False, compression="gzip")
    val_df.to_csv(cache_dir / "val_features_labels.csv.gz", index=False, compression="gzip")

    # Train & calibrate both Random Forest (baseline) and XGBoost
    candidates = {}
    for m_type in ["random_forest", "xgboost"]:
        print(f"\n--- Training {m_type.upper()} Classifier ---")
        clf = SupervisedFloodClassifier(model_type=m_type, feature_cols=feature_cols, random_state=42)
        if m_type == "xgboost":
            clf.fit(train_df, y_tr, X_val=val_df, y_val=y_val)
        else:
            clf.fit(train_df, y_tr)

        raw_val_probs = clf.predict_proba(val_df)
        cal, cal_diag = select_best_calibrator(raw_val_probs, y_val)
        cal_val_probs = cal.transform(raw_val_probs)
        thresh_info = optimize_probability_threshold(y_val, cal_val_probs, beta=1.5)
        val_metrics = evaluate_binary_flood_predictions(y_val, cal_val_probs, threshold=thresh_info["best_threshold"])

        print(f"  Best Calibrator: {cal.method} | Brier: {val_metrics['brier_score']:.5f} | LogLoss: {val_metrics['log_loss']:.5f}")
        print(f"  Tuned Threshold: {thresh_info['best_threshold']:.2f} | Val PR-AUC: {val_metrics['pr_auc']:.4f} | "
              f"Recall: {val_metrics['recall']:.4f} | Precision: {val_metrics['precision']:.4f} | F1: {val_metrics['f1']:.4f}")

        clf_path = model_dir / f"{m_type}_flood_classifier.joblib"
        clf.save(clf_path)

        imps = clf.get_feature_importances()
        imps.to_csv(res_dir / f"{m_type}_feature_importances.csv", header=["importance"])

        candidates[m_type] = {
            "classifier": clf,
            "calibrator": cal,
            "calibration_diagnostics": cal_diag,
            "threshold_tuning": thresh_info,
            "val_metrics": val_metrics,
        }

    # Select best classifier strictly on validation PR-AUC
    best_type = max(candidates.keys(), key=lambda k: candidates[k]["val_metrics"]["pr_auc"])
    best_bundle = {
        "best_model_type": best_type,
        "feature_cols": feature_cols,
        "classifier": candidates[best_type]["classifier"],
        "calibrator": candidates[best_type]["calibrator"],
        "decision_threshold": candidates[best_type]["threshold_tuning"]["best_threshold"],
        "regional_q98_estimator": reg_q98,
    }
    joblib.dump(best_bundle, model_dir / "best_classifier_bundle.joblib")

    train_summary = {
        "best_model_type": best_type,
        "decision_threshold": best_bundle["decision_threshold"],
        "n_features": len(feature_cols),
        "train_samples": int(len(train_df)),
        "train_flood_days": int(y_tr.sum()),
        "val_samples": int(len(val_df)),
        "val_flood_days": int(y_val.sum()),
        "models": {
            k: {
                "calibrator_method": v["calibrator"].method,
                "calibration_diagnostics": v["calibration_diagnostics"],
                "threshold_tuning": v["threshold_tuning"],
                "val_metrics": v["val_metrics"],
            }
            for k, v in candidates.items()
        },
        "duration_sec": round(time.time() - t0, 1),
    }
    with open(res_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(train_summary, f, indent=2)
    print(f"\nSelected best model by Val PR-AUC: {best_type.upper()} (threshold={best_bundle['decision_threshold']:.2f})")
    print(f"Saved training summary to {res_dir / 'training_summary.json'}")


if __name__ == "__main__":
    main()
