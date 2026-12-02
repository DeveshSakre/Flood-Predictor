"""
End-to-End Operational Strict t-1 Flood Prediction CLI & Inference Engine.

Pipeline:
1. Configurable raw/processed paths (supports --raw_dir / FLOOD_RAW_DIR).
2. Strict t-1 weather & antecedent causal windowing (physically strips/masks any
   observed meteorology at or after target date `t` so same-day weather leakage
   is impossible).
3. Frozen Option B hydrological discharge prediction (`RegionalTCN` + `RiverGAT`
   within isolated partition graph or isolated node for ungauged demo basins +
   `QuantileHead`) -> non-negative `[Q10, Q50, Q90]` in m3/s.
4. Strict causal `t-1` feature engineering (`forcing_lag_days=1`, 47 features)
   including train-fitted `RegionalQ98Estimator`.
5. Frozen strict `t-1` XGBoost flood classifier + validation-selected
   experimental two-tier screening thresholds (`ALERT = 0.21`, `HIGH_RISK = 0.69`;
   NOT official CWC warning categories) + explicit `UNKNOWN` handling whenever
   inputs, history (<64 prior days), or predictions are unavailable/invalid.

Usage:
    python -m src.predict --catchment_id 12026 --date 2005-08-18
    python -m src.predict --catchment_id 05020 --date 2005-08-18 --json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from src.data.loaders import (
    load_catchment_forcing,
    load_split_catchment_ids,
    load_static_attributes,
)
from src.data.preprocessing import Preprocessor
from src.flood_classifier.calibration import classify_experimental_flood_tiers
from src.flood_classifier.feature_builder import (
    build_catchment_causal_features,
    get_classifier_feature_columns,
    load_raw_approved_static_subset,
)
from src.flood_risk.thresholds import normalize_catchment_id
from src.models.gat_config import GATConfig
from src.models.regional_tcn import RegionalTCN
from src.models.river_gat import RiverGAT
from src.uncertainty.quantile_regression import QuantileHead
from src.utils.config import get_repo_root

OPTION_B_FEATURE_COLS = [
    "prcp(mm/day)", "tmax(C)", "tmin(C)", "srad_lw(w/m2)", "srad_sw(w/m2)",
    "wind_u(m/s)", "wind_v(m/s)", "rel_hum(%)", "pet_gleam(mm/day)", "aet_gleam(mm/day)",
    "evap_canopy(mm/day)", "evap_surface(mm/day)", "sm_lvl1(kg/m2)", "sm_lvl2(kg/m2)",
    "sm_lvl3(kg/m2)", "sm_lvl4(kg/m2)", "sin_month", "cos_month", "sin_doy", "cos_doy",
]

EXPERIMENTAL_ALERT_THRESHOLD = 0.21      # Validation FAR <= 1% on strict t-1 XGBoost
EXPERIMENTAL_HIGH_RISK_THRESHOLD = 0.69  # Validation FAR <= 0.1% on strict t-1 XGBoost
SEQ_LEN = 64
DYNAMICS_LOOKBACK_DAYS = 30  # Ensures 30-day rolling surge & diff features match full-series inference


def resolve_raw_data_dir(raw_dir: Optional[Path | str] = None) -> Tuple[Path, Path]:
    """
    Resolve raw data root (`data/raw`) and CAMELS-IND base (`.../CAMELS_IND_All_Catchments`)
    from `--raw_dir`, `FLOOD_RAW_DIR`, or default repo layout.
    """
    if raw_dir is not None:
        base = Path(raw_dir)
    else:
        env_dir = os.environ.get("FLOOD_RAW_DIR")
        base = Path(env_dir) if env_dir else (get_repo_root() / "data" / "raw")

    if (base / "CAMELS_IND_All_Catchments").exists():
        return base, base / "CAMELS_IND_All_Catchments"
    if (base / "attributes_csv").exists() or (base / "forcing_data").exists():
        return base.parent, base
    return base, base / "CAMELS_IND_All_Catchments"


class EndToEndFloodPredictor:
    """Reusable, partition-isolated end-to-end strict t-1 flood risk inference engine."""

    def __init__(
        self,
        repo_root: Optional[Path] = None,
        raw_dir: Optional[Path | str] = None,
        alert_threshold: float = EXPERIMENTAL_ALERT_THRESHOLD,
        high_risk_threshold: float = EXPERIMENTAL_HIGH_RISK_THRESHOLD,
    ) -> None:
        self.repo_root = Path(repo_root) if repo_root else get_repo_root()
        self.data_dir = self.repo_root / "data" / "processed"
        self.raw_base_dir, self.camels_dir = resolve_raw_data_dir(raw_dir)
        self.alert_threshold = float(alert_threshold)
        self.high_risk_threshold = float(high_risk_threshold)

        # Validate frozen strict t-1 causal feature schema
        self.expected_feature_cols = get_classifier_feature_columns(
            include_regional_ratio=True,
            forcing_lag_days=1,
        )

        # Load Option B checkpoints
        tcn_path = self.repo_root / "models" / "regional_tcn" / "regional_tcn_best.pt"
        gat_path = self.repo_root / "models" / "gat" / "river_gat_encoder.pt"
        edge_scaler_path = self.repo_root / "models" / "gat" / "edge_scaler.joblib"
        node_scaler_path = self.data_dir / "scalers" / "graph_node_scaler.joblib"
        q_path = self.repo_root / "models" / "quantile" / "option_b_quantile_head_best.pt"
        clf_bundle_path = self.repo_root / "models" / "flood_classifier_strict_t1" / "best_strict_t1_bundle.joblib"

        for p in [tcn_path, gat_path, edge_scaler_path, node_scaler_path, q_path, clf_bundle_path]:
            if not p.exists():
                raise FileNotFoundError(f"Required model/scaler checkpoint missing: {p}")

        tcn_ckpt = torch.load(tcn_path, map_location="cpu", weights_only=False)
        self.tcn_model = RegionalTCN()
        self.tcn_model.load_state_dict(tcn_ckpt["model_state_dict"])
        self.tcn_model.eval()
        self.target_mean = float(tcn_ckpt["target_mean"])
        self.target_std = float(tcn_ckpt["target_std"])

        gat_ckpt = torch.load(gat_path, map_location="cpu", weights_only=False)
        self.gat_model = RiverGAT(GATConfig(spatial_embedding_dim=64))
        self.gat_model.load_state_dict(gat_ckpt)
        self.gat_model.eval()
        self.node_scaler = joblib.load(node_scaler_path)
        self.edge_scaler = joblib.load(edge_scaler_path)

        q_ckpt = torch.load(q_path, map_location="cpu", weights_only=False)
        self.q_model = QuantileHead(
            input_dim=192,
            hidden_dim=256,
            num_blocks=4,
            dropout=0.10,
            quantiles=(0.10, 0.50, 0.90),
            positive_output=False,
        )
        self.q_model.load_state_dict(q_ckpt["model_state_dict"])
        self.q_model.eval()

        self.preprocessor = Preprocessor()
        self.static_all = load_static_attributes(data_dir=str(self.data_dir), raw_dir=str(self.raw_base_dir))
        raw_attr_dir = self.camels_dir / "attributes_csv"
        self.raw_static_subset = load_raw_approved_static_subset(raw_attr_dir) if raw_attr_dir.exists() else pd.DataFrame()
        self.splits = load_split_catchment_ids(data_dir=str(self.data_dir))

        cg_path = self.data_dir / "catchment_groups.csv"
        self.cg_df = pd.read_csv(cg_path, dtype={"gauge_id": str})
        self.cg_df["gauge_id"] = self.cg_df["gauge_id"].map(normalize_catchment_id)
        self.cg_df = self.cg_df.set_index("gauge_id")

        # Strict t-1 XGBoost classifier bundle
        self.clf_bundle = joblib.load(clf_bundle_path)
        if list(self.clf_bundle["feature_cols"]) != self.expected_feature_cols:
            raise ValueError("Classifier bundle feature schema mismatch with strict t-1 causal features!")
        self.classifier = self.clf_bundle["classifier"]
        self.val_calibrator = self.clf_bundle["calibrator"]
        self.regional_q98_estimator = self.clf_bundle["regional_q98_estimator"]

        # Cache per-partition GAT embeddings on demand (strictly partition-isolated)
        self._gat_cache: Dict[str, Tuple[torch.Tensor, Dict[str, int]]] = {}

    def _get_partition(self, gid: str) -> str:
        for split_key, label in [
            ("train", "TRAIN"),
            ("val", "VAL"),
            ("test", "TEST"),
            ("ungauged_demo", "UNGAUGED_DEMO"),
        ]:
            if gid in self.splits.get(split_key, []):
                return label
        return "UNSEEN_OTHER"

    def _get_gat_embedding(self, gid: str, partition: str) -> torch.Tensor:
        """
        Return frozen [1, 64] RiverGAT spatial embedding using strictly partition-isolated graphs.
        For unmapped ungauged catchments (such as the 5 operational demo basins lacking HydroRIVERS IDs),
        uses `cwc_area` (where available) for UPLAND_SKM and training mean (0.0 standardized) for remaining
        reach attributes with zero edges.
        """
        split_map = {"TRAIN": "train", "VAL": "val", "TEST": "test"}
        node_cols = ["UPLAND_SKM", "CATCH_SKM", "DIST_DN_KM", "DIST_UP_KM", "ORD_STRA", "ORD_CLAS"]
        edge_cols = ["routing_distance_km", "steps", "drainage_area_ratio", "stream_order_delta"]

        if partition in split_map:
            split_name = split_map[partition]
            if split_name not in self._gat_cache:
                nodes_df = pd.read_csv(self.data_dir / "graph" / f"nodes_{split_name}.csv", dtype={"gauge_id": str})
                nodes_df["gauge_id"] = nodes_df["gauge_id"].map(normalize_catchment_id)
                edges_df = pd.read_csv(self.data_dir / "graph" / f"edges_{split_name}.csv")
                x_nodes = torch.tensor(
                    self.node_scaler.transform(nodes_df[node_cols].to_numpy(dtype=np.float32)),
                    dtype=torch.float32,
                )
                if len(edges_df) > 0:
                    edge_index = torch.stack([
                        torch.tensor(edges_df["source_idx"].to_numpy(), dtype=torch.long),
                        torch.tensor(edges_df["target_idx"].to_numpy(), dtype=torch.long),
                    ], dim=0)
                    edge_attr = torch.tensor(
                        self.edge_scaler.transform(edges_df[edge_cols].to_numpy(dtype=np.float32)),
                        dtype=torch.float32,
                    )
                else:
                    edge_index = torch.empty((2, 0), dtype=torch.long)
                    edge_attr = torch.empty((0, len(edge_cols)), dtype=torch.float32)

                with torch.no_grad():
                    gat_emb = self.gat_model(x_nodes, edge_index, edge_attr)
                gid_to_idx = {g: i for i, g in enumerate(nodes_df["gauge_id"])}
                self._gat_cache[split_name] = (gat_emb, gid_to_idx)

            emb_table, idx_map = self._gat_cache[split_name]
            if gid in idx_map:
                return emb_table[idx_map[gid]].unsqueeze(0)

        # Unmapped / ungauged demo fallback node
        x_scaled = np.zeros((1, len(node_cols)), dtype=np.float32)
        if gid in self.cg_df.index and pd.notna(self.cg_df.loc[gid].get("cwc_area")):
            cwc_area = float(self.cg_df.loc[gid, "cwc_area"])
            upland_mean = float(self.node_scaler.mean_[0])
            upland_std = float(self.node_scaler.scale_[0])
            x_scaled[0, 0] = (cwc_area - upland_mean) / upland_std

        ei = torch.empty((2, 0), dtype=torch.long)
        ea = torch.empty((0, len(edge_cols)), dtype=torch.float32)
        with torch.no_grad():
            return self.gat_model(torch.tensor(x_scaled, dtype=torch.float32), ei, ea)

    def _unknown_response(
        self,
        gid: str,
        date_str: str,
        partition: str,
        reason: str,
    ) -> Dict[str, Any]:
        return {
            "catchment_id": gid,
            "date": date_str,
            "partition": partition,
            "status": "UNKNOWN / INSUFFICIENT DATA",
            "status_reason": reason,
            "causality_mode": "STRICT_T_MINUS_1 (zero same-day weather fallback)",
            "predicted_discharge_m3s": None,
            "q10_m3s": None,
            "q50_m3s": None,
            "q90_m3s": None,
            "raw_classifier_score": None,
            "experimental_risk_score": None,
            "flood_probability": None,
            "flood_prediction": "UNKNOWN",
            "risk_category": "UNKNOWN",
            "risk_category_note": "Experimental ML tiers (NORMAL / ALERT / HIGH_RISK / UNKNOWN); NOT official CWC levels.",
            "calibration_status": "UNAVAILABLE",
            "thresholds_applied": {
                "alert_threshold": self.alert_threshold,
                "high_risk_threshold": self.high_risk_threshold,
            },
        }

    def predict(
        self,
        catchment_id: str,
        date: str,
        forcing_df_override: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Run strict t-1 causal end-to-end discharge + flood risk prediction for one catchment-date."""
        try:
            gid = normalize_catchment_id(catchment_id)
        except Exception as exc:
            return self._unknown_response(str(catchment_id), str(date), "UNKNOWN", f"Invalid catchment_id: {exc}")

        try:
            target_dt = pd.Timestamp(date).normalize()
            date_str = target_dt.strftime("%Y-%m-%d")
        except Exception as exc:
            return self._unknown_response(gid, str(date), self._get_partition(gid), f"Invalid date format '{date}': {exc}")

        partition = self._get_partition(gid)

        # Static attributes check (processed 129-dim for Option B + unscaled 15-dim approved subset for classifier)
        if gid not in self.static_all.index or gid not in self.raw_static_subset.index:
            return self._unknown_response(gid, date_str, partition, f"Catchment {gid} has no complete static physiographic record.")
        static_row = self.static_all.loc[gid]
        raw_static_row = self.raw_static_subset.loc[gid]
        if static_row.isna().any() or raw_static_row.isna().any():
            return self._unknown_response(gid, date_str, partition, f"Catchment {gid} static attributes contain NaN values.")

        # Load meteorological forcing strictly BEFORE target date (zero same-day fallback)
        if forcing_df_override is not None:
            df_raw = forcing_df_override.copy()
        else:
            try:
                df_raw = load_catchment_forcing(gid, raw_dir=str(self.raw_base_dir))
            except FileNotFoundError:
                return self._unknown_response(gid, date_str, partition, f"Forcing file not found for catchment {gid} under {self.raw_base_dir}.")

        if df_raw.empty:
            return self._unknown_response(gid, date_str, partition, f"Empty forcing DataFrame for catchment {gid}.")

        df_raw = df_raw.copy()
        df_raw["date_dt"] = pd.to_datetime(df_raw[["year", "month", "day"]])
        # HARD CAUSAL BARRIER: discard any rows at >= target_dt before feature or Option B calculation
        df_causal = df_raw[df_raw["date_dt"] < target_dt].sort_values("date_dt").drop_duplicates("date_dt").reset_index(drop=True)

        if len(df_causal) < SEQ_LEN:
            return self._unknown_response(
                gid,
                date_str,
                partition,
                f"Insufficient historical forcing before {date_str}: need >= {SEQ_LEN} days, got {len(df_causal)}.",
            )

        # Append blank row for target date (calendar dates only, forcing NaN) so index[t] predicts day t using t-64..t-1
        last_hist_dt = df_causal["date_dt"].iloc[-1]
        if (target_dt - last_hist_dt).days != 1:
            return self._unknown_response(
                gid,
                date_str,
                partition,
                f"Missing immediately preceding day t-1 forcing before {date_str} (latest prior date: {last_hist_dt.strftime('%Y-%m-%d')}).",
            )

        blank_target = {c: np.nan for c in df_causal.columns}
        blank_target["year"] = target_dt.year
        blank_target["month"] = target_dt.month
        blank_target["day"] = target_dt.day
        blank_target["date_dt"] = target_dt
        df_causal_with_target = pd.concat([df_causal, pd.DataFrame([blank_target])], ignore_index=True)

        # Restrict window slice for efficiency (last DYNAMICS_LOOKBACK_DAYS - 1 + SEQ_LEN days before t, plus row t)
        needed_rows = SEQ_LEN + DYNAMICS_LOOKBACK_DAYS + 15
        if len(df_causal_with_target) > needed_rows:
            df_slice = df_causal_with_target.iloc[-needed_rows:].reset_index(drop=True)
        else:
            df_slice = df_causal_with_target

        # Validate that the 64-day lookback window ending at t-1 has finite meteorological inputs
        phys_cols = OPTION_B_FEATURE_COLS[:16]
        t_idx = len(df_slice) - 1
        lookback_phys = df_slice.iloc[t_idx - SEQ_LEN : t_idx][phys_cols]
        if lookback_phys.isna().any().any():
            return self._unknown_response(
                gid,
                date_str,
                partition,
                f"Missing/NaN values inside 64-day meteorological lookback window ending {(target_dt - pd.Timedelta(days=1)).strftime('%Y-%m-%d')}.",
            )

        # Transform dynamic forcings & build Option B quantile series for [t - k .. t]
        # Note: row t itself has NaN forcing, which is NEVER fed into RegionalTCN because windows slice [idx - 64 : idx]
        df_hist_only = df_slice.iloc[:-1]
        df_norm = self.preprocessor.transform_dynamic(df_hist_only)
        dt_hist = df_hist_only["date_dt"]
        df_norm["sin_month"] = np.sin(2.0 * np.pi * dt_hist.dt.month / 12.0)
        df_norm["cos_month"] = np.cos(2.0 * np.pi * dt_hist.dt.month / 12.0)
        df_norm["sin_doy"] = np.sin(2.0 * np.pi * dt_hist.dt.dayofyear / 365.25)
        df_norm["cos_doy"] = np.cos(2.0 * np.pi * dt_hist.dt.dayofyear / 365.25)
        dyn_mat = df_norm[OPTION_B_FEATURE_COLS].to_numpy(dtype=np.float32)  # length == len(df_slice) - 1

        # Target positions run from max(SEQ_LEN, len(df_slice) - DYNAMICS_LOOKBACK_DAYS) .. len(df_slice) - 1
        start_pos = max(SEQ_LEN, len(df_slice) - DYNAMICS_LOOKBACK_DAYS)
        pred_dates = df_slice["date_dt"].iloc[start_pos:].dt.strftime("%Y-%m-%d").tolist()

        seq_windows = np.stack([dyn_mat[pos - SEQ_LEN : pos] for pos in range(start_pos, len(df_slice))], axis=0)
        if np.isnan(seq_windows[-1]).any():
            return self._unknown_response(gid, date_str, partition, "NaN encountered in final normalized 64-day input tensor.")

        stat_vec = static_row.to_numpy(dtype=np.float32)
        gat_vec = self._get_gat_embedding(gid, partition)  # [1, 64]

        n_b = seq_windows.shape[0]
        bx_d = torch.from_numpy(np.ascontiguousarray(seq_windows))
        bx_s = torch.from_numpy(stat_vec).unsqueeze(0).expand(n_b, -1)
        h_gat = gat_vec.expand(n_b, -1)

        with torch.no_grad():
            h_tcn = self.tcn_model(bx_d, bx_s, mode="embedding")
            coupled = torch.cat([h_tcn, h_gat], dim=1)
            q_norm = self.q_model(coupled).numpy()

        q10 = np.maximum(0.0, q_norm[:, 0] * self.target_std + self.target_mean)
        q50 = np.maximum(q10, np.maximum(0.0, q_norm[:, 1] * self.target_std + self.target_mean))
        q90 = np.maximum(q50, np.maximum(0.0, q_norm[:, 2] * self.target_std + self.target_mean))

        preds_df = pd.DataFrame({
            "date": pred_dates,
            "q10": q10.astype(np.float64),
            "q50": q50.astype(np.float64),
            "q90": q90.astype(np.float64),
        })

        reg_q98 = float(self.regional_q98_estimator.predict(self.raw_static_subset.loc[[gid]]).iloc[0])
        features_df = build_catchment_causal_features(
            preds_df=preds_df,
            forcing_df=df_slice,  # Strictly masked < target_dt (+ NaN row at target_dt)
            static_row=raw_static_row,
            regional_q98_est=reg_q98,
            forcing_lag_days=1,
        )

        target_feat_row = features_df[features_df["date"] == date_str]
        if target_feat_row.empty:
            return self._unknown_response(gid, date_str, partition, f"Failed to align causal features for {date_str}.")

        X_row = target_feat_row[self.expected_feature_cols]
        if X_row.isna().any().any():
            nan_cols = X_row.columns[X_row.isna().iloc[0]].tolist()
            return self._unknown_response(gid, date_str, partition, f"Missing strict t-1 causal features for {date_str}: {nan_cols}")

        raw_score = float(self.classifier.predict_proba(X_row)[0])
        val_iso_score = float(self.val_calibrator.transform(np.array([raw_score]))[0])
        tier = str(
            classify_experimental_flood_tiers(
                np.array([val_iso_score]),
                alert_threshold=self.alert_threshold,
                high_risk_threshold=self.high_risk_threshold,
            )[0]
        )
        flood_pred = "YES" if val_iso_score >= self.alert_threshold else "NO"

        final_q10 = float(target_feat_row["q10"].iloc[0])
        final_q50 = float(target_feat_row["q50"].iloc[0])
        final_q90 = float(target_feat_row["q90"].iloc[0])

        return {
            "catchment_id": gid,
            "date": date_str,
            "partition": partition,
            "status": "OK",
            "status_reason": "Valid strict t-1 forecast issued without same-day weather access.",
            "causality_mode": "STRICT_T_MINUS_1 (zero same-day weather fallback)",
            "predicted_discharge_m3s": round(final_q50, 3),
            "q10_m3s": round(final_q10, 3),
            "q50_m3s": round(final_q50, 3),
            "q90_m3s": round(final_q90, 3),
            "regional_q98_est_m3s": round(reg_q98, 3),
            "raw_classifier_score": round(raw_score, 6),
            "experimental_risk_score": round(val_iso_score, 6),
            "flood_probability": round(val_iso_score, 6),
            "flood_prediction": flood_pred,
            "risk_category": tier,
            "risk_category_note": (
                "Experimental ML two-tier alert category (NORMAL / ALERT / HIGH_RISK / UNKNOWN); "
                "NOT an official Central Water Commission (CWC) warning level."
            ),
            "calibration_status": (
                "EXPERIMENTAL_RISK_SCORE (Validation Isotonic ranking score calibrated to validation prevalence; "
                "not guaranteed calibrated under low-prevalence geographical shift such as 3-catchment Narmada test.)"
            ),
            "thresholds_applied": {
                "alert_threshold": self.alert_threshold,
                "high_risk_threshold": self.high_risk_threshold,
                "selection_basis": "Validation FAR<=1% (0.21) & Validation FAR<=0.1% (0.69) on Strict t-1 XGBoost",
            },
        }


def predict_flood_risk(
    catchment_id: str,
    date: str,
    raw_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Convenience functional API for single catchment-date operational strict t-1 prediction."""
    engine = EndToEndFloodPredictor(raw_dir=raw_dir)
    return engine.predict(catchment_id=catchment_id, date=date)


def _format_human_readable(res: Dict[str, Any]) -> str:
    lines = [
        "=" * 78,
        f"FLOOD PREDICTOR — STRICT t-1 CAUSAL INFERENCE ({res['catchment_id']} | {res['date']})",
        "=" * 78,
        f"Status             : {res['status']} ({res['partition']})",
        f"Causality Mode     : {res['causality_mode']}",
    ]
    if res["status"] != "OK":
        lines.append(f"Reason             : {res['status_reason']}")
        lines.append(f"Flood Prediction   : {res['flood_prediction']}")
        lines.append(f"Risk Category      : {res['risk_category']}")
        lines.append("=" * 78)
        return "\n".join(lines)

    lines.extend([
        f"Predicted Q50      : {res['predicted_discharge_m3s']:.3f} m3/s "
        f"(80% Interval: Q10={res['q10_m3s']:.3f}, Q90={res['q90_m3s']:.3f} m3/s)",
        f"Regional Q98 Proxy : {res['regional_q98_est_m3s']:.3f} m3/s",
        f"Raw XGB Score      : {res['raw_classifier_score']:.4f}",
        f"Exp. Risk Score    : {res['experimental_risk_score']:.4f} (Val-Isotonic rank score)",
        f"Flood Prediction   : {res['flood_prediction']} (ALERT threshold >= {res['thresholds_applied']['alert_threshold']:.2f})",
        f"Risk Category      : {res['risk_category']} (Experimental: ALERT>={res['thresholds_applied']['alert_threshold']:.2f}, HIGH_RISK>={res['thresholds_applied']['high_risk_threshold']:.2f})",
        f"Calibration Note   : {res['calibration_status']}",
        f"Disclaimer         : {res['risk_category_note']}",
        "=" * 78,
    ])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="End-to-end strict t-1 flood discharge & risk CLI predictor."
    )
    parser.add_argument("--catchment_id", required=True, help="CAMELS-IND 5-digit catchment ID (e.g. 12026 or 05020)")
    parser.add_argument("--date", required=True, help="Target forecast date YYYY-MM-DD (e.g. 2005-08-18)")
    parser.add_argument("--raw_dir", default=None, help="Optional override path to CAMELS_IND_All_Catchments")
    parser.add_argument("--json", action="store_true", help="Emit JSON output instead of formatted report")
    args = parser.parse_args(argv)

    result = predict_flood_risk(
        catchment_id=args.catchment_id,
        date=args.date,
        raw_dir=args.raw_dir,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_format_human_readable(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
