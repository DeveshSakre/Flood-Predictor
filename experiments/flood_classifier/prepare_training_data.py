"""
Stage 4 Data Preparation: Strictly Fold-Isolated Out-of-Fold (OOF) Forecast Generation
& Out-of-Sample Option B Continuous Inference (1980-2020).

1. For the 169 SOURCE_GAUGED_TRAIN catchments (split into 5 hydrologically isolated
   folds in data/processed/oof_fold_assignments.csv):
   - Fits fold-specific dynamic scalers, static imputers/scalers, node/edge scalers,
     RiverGAT spatial encoder, RegionalTCN temporal encoder, and QuantileHead
     STRICTLY on the 4 training folds (oof_fold != k).
   - Generates continuous daily OOF forecasts (q10, q50, q90) for the 66 matched
     INDOFLOODS catchments in the held-out fold k (1980-03-05 to 2020-12-31).
2. For HELD_OUT_GAUGED_VAL (14 matched catchments), HELD_OUT_GAUGED_TEST (3 matched
   Narmada catchments), and OPERATIONAL_UNGAUGED_DEPLOYMENT (5 zero-flow demo catchments):
   - Runs the existing frozen Option B stack (models/regional_tcn/regional_tcn_best.pt,
     models/gat/river_gat_encoder.pt, models/quantile/option_b_quantile_head_best.pt)
     which is 100% out-of-sample for Val, Test, and Demo.
   - Preserves all existing model checkpoints untouched.

Outputs under results/flood_classifier/cache/:
- oof_train_forecasts.parquet / .csv.gz
- val_forecasts_1980_2020.csv.gz
- test_matched_forecasts_1980_2020.csv.gz
- demo_forecasts_1980_2020.csv.gz
- oof_generation_metadata.json
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.reproducibility import set_seed
from src.data.loaders import load_catchment_forcing, load_static_attributes, load_split_catchment_ids
from src.data.preprocessing import Preprocessor
from src.models.regional_tcn import RegionalTCN
from src.models.gat_config import GATConfig
from src.models.river_gat import RiverGAT
from src.uncertainty.quantile_regression import QuantileHead
from src.uncertainty.quantile_loss import MultiQuantilePinballLoss
from src.flood_risk.thresholds import normalize_catchment_id

PHYSICAL_FORCING_COLS = [
    "prcp(mm/day)", "tmax(C)", "tmin(C)", "srad_lw(w/m2)", "srad_sw(w/m2)",
    "wind_u(m/s)", "wind_v(m/s)", "rel_hum(%)", "pet_gleam(mm/day)", "aet_gleam(mm/day)",
    "evap_canopy(mm/day)", "evap_surface(mm/day)", "sm_lvl1(kg/m2)", "sm_lvl2(kg/m2)",
    "sm_lvl3(kg/m2)", "sm_lvl4(kg/m2)",
]
CYCLICAL_COLS = ["sin_month", "cos_month", "sin_doy", "cos_doy"]
FEATURE_COLS = PHYSICAL_FORCING_COLS + CYCLICAL_COLS
NODE_COLS = ["UPLAND_SKM", "CATCH_SKM", "DIST_DN_KM", "DIST_UP_KM", "ORD_STRA", "ORD_CLAS"]
EDGE_COLS = ["routing_distance_km", "steps", "drainage_area_ratio", "stream_order_delta"]


def _load_raw_static_encoded(attr_dir: Path, preproc: Preprocessor) -> pd.DataFrame:
    """Load raw approved CAMELS-IND tables and apply deterministic one-hot encoding."""
    approved_tables = ["anth", "clim", "geol", "land", "soil", "topo"]
    dfs = {}
    for tbl in approved_tables:
        df_t = pd.read_csv(attr_dir / f"camels_ind_{tbl}.csv", dtype={"gauge_id": str})
        df_t["gauge_id"] = df_t["gauge_id"].map(normalize_catchment_id)
        dfs[tbl] = df_t

    merged = dfs["topo"][["gauge_id"]].copy()
    for tbl in approved_tables:
        merged = merged.merge(dfs[tbl], on="gauge_id")

    encoded = preproc.encode_categorical_static(merged)
    encoded.index = merged["gauge_id"]
    return encoded


def _fit_transform_fold_static(
    encoded_static: pd.DataFrame,
    static_feature_order: List[str],
    domain_zero_cols: List[str],
    train_ids: List[str],
    eval_ids: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit imputation medians & StandardScaler strictly on `train_ids`, transform both."""
    tr_df = encoded_static.loc[train_ids, static_feature_order].copy()
    ev_df = encoded_static.loc[eval_ids, static_feature_order].copy()

    for col in domain_zero_cols:
        if col in tr_df.columns:
            tr_df[col] = pd.to_numeric(tr_df[col], errors="coerce").fillna(0.0)
            ev_df[col] = pd.to_numeric(ev_df[col], errors="coerce").fillna(0.0)

    for col in static_feature_order:
        tr_vals = pd.to_numeric(tr_df[col], errors="coerce")
        med = float(tr_vals.median()) if tr_vals.notna().any() else 0.0
        tr_df[col] = tr_vals.fillna(med)
        ev_df[col] = pd.to_numeric(ev_df[col], errors="coerce").fillna(med)

    scaler = StandardScaler()
    tr_scaled = pd.DataFrame(
        scaler.fit_transform(tr_df.to_numpy(dtype=np.float64)),
        index=train_ids,
        columns=static_feature_order,
    )
    ev_scaled = pd.DataFrame(
        scaler.transform(ev_df.to_numpy(dtype=np.float64)),
        index=eval_ids,
        columns=static_feature_order,
    )
    return tr_scaled, ev_scaled


def _fit_fold_dynamic_stats(train_ids: List[str], forcings_cache: Dict[str, pd.DataFrame]) -> Dict[str, Tuple[float, float]]:
    """Compute per-feature mean & std strictly over `train_ids` daily forcings."""
    sums = np.zeros(len(PHYSICAL_FORCING_COLS), dtype=np.float64)
    sq_sums = np.zeros(len(PHYSICAL_FORCING_COLS), dtype=np.float64)
    n_total = 0
    for gid in train_ids:
        arr = forcings_cache[gid][PHYSICAL_FORCING_COLS].to_numpy(dtype=np.float64)
        sums += arr.sum(axis=0)
        sq_sums += (arr ** 2).sum(axis=0)
        n_total += arr.shape[0]
    means = sums / n_total
    stds = np.sqrt(np.maximum(sq_sums / n_total - means ** 2, 1e-12))
    return {col: (float(m), float(s)) for col, m, s in zip(PHYSICAL_FORCING_COLS, means, stds)}


def _build_dynamic_matrix(df_raw: pd.DataFrame, dyn_stats: Dict[str, Tuple[float, float]]) -> np.ndarray:
    """Normalize dynamic forcings with given stats and append cyclical calendar encodings."""
    out = pd.DataFrame(index=df_raw.index)
    for col in PHYSICAL_FORCING_COLS:
        mean, std = dyn_stats[col]
        out[col] = (df_raw[col].to_numpy(dtype=np.float64) - mean) / (std if std > 1e-8 else 1.0)
    dt = pd.to_datetime(df_raw[["year", "month", "day"]])
    out["sin_month"] = np.sin(2.0 * np.pi * dt.dt.month / 12.0)
    out["cos_month"] = np.cos(2.0 * np.pi * dt.dt.month / 12.0)
    out["sin_doy"] = np.sin(2.0 * np.pi * dt.dt.dayofyear / 365.25)
    out["cos_doy"] = np.cos(2.0 * np.pi * dt.dt.dayofyear / 365.25)
    return out[FEATURE_COLS].to_numpy(dtype=np.float32)


def _build_subgraph_tensors(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    subset_ids: List[str],
    node_scaler: StandardScaler,
    edge_scaler: StandardScaler,
    fit_scalers: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int]]:
    """Extract induced subgraph for `subset_ids` and scale node/edge attributes."""
    sub_nodes = nodes_df[nodes_df["gauge_id"].isin(subset_ids)].copy().sort_values("gauge_id").reset_index(drop=True)
    gid_to_idx = {gid: i for i, gid in enumerate(sub_nodes["gauge_id"])}

    sub_edges = edges_df[
        edges_df["source_gauge"].isin(gid_to_idx) & edges_df["target_gauge"].isin(gid_to_idx)
    ].copy()

    x_raw = sub_nodes[NODE_COLS].to_numpy(dtype=np.float64)
    if fit_scalers:
        x_scaled = node_scaler.fit_transform(x_raw)
    else:
        x_scaled = node_scaler.transform(x_raw)

    if len(sub_edges) > 0:
        src = [gid_to_idx[g] for g in sub_edges["source_gauge"]]
        dst = [gid_to_idx[g] for g in sub_edges["target_gauge"]]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        ea_raw = sub_edges[EDGE_COLS].to_numpy(dtype=np.float64)
        ea_scaled = edge_scaler.fit_transform(ea_raw) if fit_scalers else edge_scaler.transform(ea_raw)
        edge_attr = torch.tensor(ea_scaled, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        ea_empty = np.zeros((0, len(EDGE_COLS)), dtype=np.float64)
        if fit_scalers:
            edge_scaler.fit(np.zeros((1, len(EDGE_COLS)), dtype=np.float64))
        edge_attr = torch.tensor(ea_empty, dtype=torch.float32)

    return torch.tensor(x_scaled, dtype=torch.float32), edge_index, edge_attr, gid_to_idx


def _train_fold_gat(
    x_tr: torch.Tensor,
    ei_tr: torch.Tensor,
    ea_tr: torch.Tensor,
    seed: int,
) -> RiverGAT:
    """Train fold-specific RiverGAT via 5-epoch node-feature reconstruction strictly on train_k."""
    set_seed(seed)
    gat = RiverGAT(GATConfig(spatial_embedding_dim=64))
    decoder = nn.Linear(64, len(NODE_COLS))
    opt = torch.optim.Adam(list(gat.parameters()) + list(decoder.parameters()), lr=1e-3)
    loss_fn = nn.MSELoss()
    gat.train()
    for _ in range(5):
        opt.zero_grad()
        emb = gat(x_tr, ei_tr, ea_tr)
        loss = loss_fn(decoder(emb), x_tr)
        loss.backward()
        opt.step()
    gat.eval()
    for p in gat.parameters():
        p.requires_grad = False
    return gat


def _sample_sequences(
    ids: List[str],
    dyn_mats: Dict[str, np.ndarray],
    stat_df: pd.DataFrame,
    flow_df: pd.DataFrame,
    target_mean: float,
    target_std: float,
    samples_per_basin: int,
    seq_len: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Sample balanced sequences strictly from `ids` catchments."""
    rng = np.random.default_rng(seed)
    x_d_list, x_s_list, y_list, gids_out = [], [], [], []

    for gid in ids:
        col_key = str(int(gid))
        if col_key not in flow_df.columns:
            continue
        obs = flow_df[col_key].to_numpy(dtype=np.float64)
        valid_idx = np.where((~np.isnan(obs)) & (np.arange(len(obs)) >= seq_len))[0]
        if len(valid_idx) == 0:
            continue
        chosen = rng.choice(valid_idx, size=min(samples_per_basin, len(valid_idx)), replace=False)
        d_mat = dyn_mats[gid]
        s_vec = stat_df.loc[gid].to_numpy(dtype=np.float32)
        seq_b = np.array([d_mat[idx - seq_len : idx] for idx in chosen], dtype=np.float32)
        stat_b = np.tile(s_vec, (len(chosen), 1))
        y_norm = ((obs[chosen] - target_mean) / target_std).astype(np.float32)

        x_d_list.append(torch.tensor(seq_b))
        x_s_list.append(torch.tensor(stat_b))
        y_list.append(torch.tensor(y_norm).unsqueeze(-1))
        gids_out.extend([gid] * len(chosen))

    return torch.cat(x_d_list, 0), torch.cat(x_s_list, 0), torch.cat(y_list, 0), gids_out


def _continuous_inference_for_catchments(
    catchment_ids: List[str],
    dyn_mats: Dict[str, np.ndarray],
    stat_df: pd.DataFrame,
    dates_str: np.ndarray,
    tcn_model: RegionalTCN,
    gat_emb: torch.Tensor,
    gid_to_gat_idx: Dict[str, int],
    q_model: QuantileHead,
    target_mean: float,
    target_std: float,
    seq_len: int = 64,
    batch_size: int = 512,
) -> pd.DataFrame:
    """Run continuous 1980-2020 inference (index seq_len..T-1) for listed catchments."""
    rows = []
    t_len = len(dates_str)
    valid_indices = np.arange(seq_len, t_len)
    dates_out = dates_str[valid_indices]

    tcn_model.eval()
    q_model.eval()

    for gid in catchment_ids:
        d_mat = dyn_mats[gid]
        s_vec = stat_df.loc[gid].to_numpy(dtype=np.float32)

        # Sliding window view for fast zero-copy batching: shape [N_days, seq_len, 20]
        win_view = np.lib.stride_tricks.sliding_window_view(d_mat, window_shape=seq_len, axis=0)
        # sliding_window_view on axis=0 puts window_shape at the end: [N, 20, seq_len] -> transpose
        seq_all = np.ascontiguousarray(win_view[:-1].transpose(0, 2, 1), dtype=np.float32)
        assert len(seq_all) == len(valid_indices)

        gat_vec = gat_emb[gid_to_gat_idx[gid] : gid_to_gat_idx[gid] + 1]
        stat_tensor_1 = torch.tensor(s_vec, dtype=torch.float32).unsqueeze(0)

        preds_list = []
        with torch.no_grad():
            for start in range(0, len(seq_all), batch_size):
                end = min(start + batch_size, len(seq_all))
                bx_d = torch.from_numpy(seq_all[start:end])
                bx_s = stat_tensor_1.expand(end - start, -1)
                h_tcn = tcn_model(bx_d, bx_s, mode="embedding")
                h_gat = gat_vec.expand(end - start, -1)
                coupled = torch.cat([h_tcn, h_gat], dim=-1)
                q_norm = q_model(coupled).numpy()
                preds_list.append(q_norm)

        q_arr = np.concatenate(preds_list, axis=0)
        q10 = np.maximum(0.0, q_arr[:, 0] * target_std + target_mean)
        q50 = np.maximum(0.0, q_arr[:, 1] * target_std + target_mean)
        q90 = np.maximum(0.0, q_arr[:, 2] * target_std + target_mean)
        # Ensure strict monotonicity after clipping
        q50 = np.maximum(q50, q10)
        q90 = np.maximum(q90, q50)

        df_c = pd.DataFrame(
            {
                "date": dates_out,
                "gauge_id": gid,
                "q10": q10.astype(np.float32),
                "q50": q50.astype(np.float32),
                "q90": q90.astype(np.float32),
            }
        )
        rows.append(df_c)

    return pd.concat(rows, ignore_index=True)


def main() -> None:
    t0 = time.time()
    set_seed(42)
    print("=" * 85)
    print("STAGE 4: FOLD-ISOLATED OOF & OUT-OF-SAMPLE OPTION B FORECAST GENERATION")
    print("=" * 85)

    cache_dir = REPO_ROOT / "results" / "flood_classifier" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata & matched INDOFLOODS catchments
    folds_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "oof_fold_assignments.csv", dtype={"gauge_id": str})
    folds_df["gauge_id"] = folds_df["gauge_id"].map(normalize_catchment_id)
    matching_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    elig = matching_df[matching_df["match_eligible_for_supervised"]].copy()
    elig["camels_gauge_id"] = elig["camels_gauge_id"].map(normalize_catchment_id)

    matched_train_ids = sorted(elig[elig["camels_status"] == "SOURCE_GAUGED_TRAIN"]["camels_gauge_id"].unique().tolist())
    matched_val_ids = sorted(elig[elig["camels_status"] == "HELD_OUT_GAUGED_VAL"]["camels_gauge_id"].unique().tolist())
    matched_test_ids = sorted(elig[elig["camels_status"] == "HELD_OUT_GAUGED_TEST"]["camels_gauge_id"].unique().tolist())
    demo_ids = load_split_catchment_ids()["ungauged_demo"]

    print(f"Matched targets -> Train OOF: {len(matched_train_ids)}, Val: {len(matched_val_ids)}, Test: {len(matched_test_ids)}, Demo: {len(demo_ids)}")

    # Load observed streamflow (for train target normalization ONLY inside train_k)
    flow_df = pd.read_csv(
        REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "streamflow_timeseries" / "streamflow_observed.csv"
    )
    attr_dir = REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "attributes_csv"
    preproc_global = Preprocessor()
    static_feature_order = preproc_global.static_params["features"]
    domain_zero_cols = [
        "first_dam_year", "last_dam_year", "irrigation_frac", "hydroelec_frac",
        "drinking_frac", "flood_frac", "overflow_frac", "navigation_frac",
        "tailing_frac", "geol_class_2nd_frac",
    ]
    encoded_static = _load_raw_static_encoded(attr_dir, preproc_global)

    # Load graph tables
    nodes_train_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "graph" / "nodes_train.csv", dtype={"gauge_id": str})
    nodes_train_df["gauge_id"] = nodes_train_df["gauge_id"].map(normalize_catchment_id)
    edges_train_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "graph" / "edges_train.csv", dtype={"source_gauge": str, "target_gauge": str})
    edges_train_df["source_gauge"] = edges_train_df["source_gauge"].map(normalize_catchment_id)
    edges_train_df["target_gauge"] = edges_train_df["target_gauge"].map(normalize_catchment_id)

    # Cache all needed raw forcings in memory (~150 MB total, super fast)
    all_needed_ids = sorted(set(folds_df["gauge_id"].tolist() + matched_val_ids + matched_test_ids + demo_ids))
    print(f"Loading raw daily forcings for {len(all_needed_ids)} catchments...")
    forcings_cache: Dict[str, pd.DataFrame] = {gid: load_catchment_forcing(gid) for gid in all_needed_ids}
    sample_dt = pd.to_datetime(forcings_cache[all_needed_ids[0]][["year", "month", "day"]])
    dates_str = sample_dt.dt.strftime("%Y-%m-%d").to_numpy()

    # -------------------------------------------------------------------------
    # PART 1: STRICTLY FOLD-ISOLATED 5-FOLD OOF FORECAST GENERATION (TRAIN SET)
    # -------------------------------------------------------------------------
    oof_parts: List[pd.DataFrame] = []
    fold_stats: List[Dict[str, Any]] = []

    for fold_k in range(5):
        f_start = time.time()
        fold_cache_file = cache_dir / f"oof_fold_{fold_k}.csv.gz"

        train_k_ids = sorted(folds_df[folds_df["oof_fold"] != fold_k]["gauge_id"].tolist())
        holdout_k_all = sorted(folds_df[folds_df["oof_fold"] == fold_k]["gauge_id"].tolist())
        holdout_k_matched = [g for g in holdout_k_all if g in matched_train_ids]

        if fold_cache_file.exists():
            print(f"[Fold {fold_k}] Loading cached OOF predictions from {fold_cache_file.name}")
            oof_parts.append(pd.read_csv(fold_cache_file, dtype={"gauge_id": str}))
            continue

        print(f"\n--- [Fold {fold_k}/4] Train catchments: {len(train_k_ids)} | Holdout matched: {len(holdout_k_matched)} ---")
        assert set(train_k_ids).isdisjoint(set(holdout_k_all))

        # 1. Fold-specific dynamic & static preprocessing
        dyn_stats_k = _fit_fold_dynamic_stats(train_k_ids, forcings_cache)
        dyn_mats_k = {
            gid: _build_dynamic_matrix(forcings_cache[gid], dyn_stats_k)
            for gid in (train_k_ids + holdout_k_matched)
        }
        stat_tr_k, stat_ho_k = _fit_transform_fold_static(
            encoded_static, static_feature_order, domain_zero_cols, train_k_ids, holdout_k_matched
        )

        # 2. Fold-specific target normalization (train_k ONLY)
        tr_cols = [str(int(g)) for g in train_k_ids if str(int(g)) in flow_df.columns]
        tr_flow_vals = flow_df[tr_cols].to_numpy(dtype=np.float64)
        tr_flow_vals = tr_flow_vals[~np.isnan(tr_flow_vals)]
        target_mean_k = float(np.mean(tr_flow_vals))
        target_std_k = float(np.std(tr_flow_vals))

        # 3. Fold-specific Graph & RiverGAT
        node_scaler_k = StandardScaler()
        edge_scaler_k = StandardScaler()
        x_tr_g, ei_tr_g, ea_tr_g, gid_to_tr_g = _build_subgraph_tensors(
            nodes_train_df, edges_train_df, train_k_ids, node_scaler_k, edge_scaler_k, fit_scalers=True
        )
        x_ho_g, ei_ho_g, ea_ho_g, gid_to_ho_g = _build_subgraph_tensors(
            nodes_train_df, edges_train_df, holdout_k_matched, node_scaler_k, edge_scaler_k, fit_scalers=False
        )
        gat_k = _train_fold_gat(x_tr_g, ei_tr_g, ea_tr_g, seed=42 + fold_k)
        with torch.no_grad():
            gat_emb_tr = gat_k(x_tr_g, ei_tr_g, ea_tr_g)
            gat_emb_ho = gat_k(x_ho_g, ei_ho_g, ea_ho_g)

        # 4. Fold-specific RegionalTCN (fixed cosine schedule, zero peeking at holdout_k)
        x_d_tr, x_s_tr, y_tr, seq_gids_tr = _sample_sequences(
            train_k_ids, dyn_mats_k, stat_tr_k, flow_df, target_mean_k, target_std_k,
            samples_per_basin=80, seq_len=64, seed=42 + fold_k
        )
        set_seed(42 + fold_k)
        tcn_k = RegionalTCN()
        tcn_epochs = 6
        tcn_loader = DataLoader(TensorDataset(x_d_tr, x_s_tr, y_tr), batch_size=128, shuffle=True)
        tcn_opt = torch.optim.AdamW(tcn_k.parameters(), lr=5e-4, weight_decay=1e-5)
        tcn_sched = torch.optim.lr_scheduler.CosineAnnealingLR(tcn_opt, T_max=tcn_epochs, eta_min=1e-5)
        mse = nn.MSELoss()

        tcn_k.train()
        last_tcn_loss = 0.0
        for ep in range(1, tcn_epochs + 1):
            ep_loss = 0.0
            for b_d, b_s, b_y in tcn_loader:
                tcn_opt.zero_grad()
                pred = tcn_k(b_d, b_s, mode="point")
                loss = mse(pred, b_y)
                loss.backward()
                nn.utils.clip_grad_norm_(tcn_k.parameters(), 1.0)
                tcn_opt.step()
                ep_loss += loss.item() * len(b_d)
            tcn_sched.step()
            last_tcn_loss = ep_loss / len(x_d_tr)
            print(f"  [Fold {fold_k}] TCN Epoch {ep}/{tcn_epochs} | Train MSE: {last_tcn_loss:.4f}")

        tcn_k.eval()
        for p in tcn_k.parameters():
            p.requires_grad = False

        # 5. Fold-specific QuantileHead
        with torch.no_grad():
            tcn_embs = []
            for start in range(0, len(x_d_tr), 512):
                end = min(start + 512, len(x_d_tr))
                tcn_embs.append(tcn_k(x_d_tr[start:end], x_s_tr[start:end], mode="embedding"))
            h_tcn_tr = torch.cat(tcn_embs, dim=0)
            gat_idx_tr = torch.tensor([gid_to_tr_g[g] for g in seq_gids_tr], dtype=torch.long)
            h_gat_tr = gat_emb_tr[gat_idx_tr]
            x_coupled_tr = torch.cat([h_tcn_tr, h_gat_tr], dim=-1)

        set_seed(42 + fold_k)
        q_k = QuantileHead(input_dim=192, hidden_dim=256, num_blocks=4, dropout=0.10, quantiles=(0.10, 0.50, 0.90), positive_output=False)
        q_epochs = 15
        q_loader = DataLoader(TensorDataset(x_coupled_tr, y_tr), batch_size=128, shuffle=True)
        q_opt = torch.optim.AdamW(q_k.parameters(), lr=1e-3, weight_decay=1e-4)
        q_sched = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=q_epochs, eta_min=1e-5)
        pinball = MultiQuantilePinballLoss(quantiles=(0.10, 0.50, 0.90))

        q_k.train()
        last_q_loss = 0.0
        for ep in range(1, q_epochs + 1):
            ep_loss = 0.0
            for b_x, b_y in q_loader:
                q_opt.zero_grad()
                loss = pinball(q_k(b_x), b_y)
                loss.backward()
                nn.utils.clip_grad_norm_(q_k.parameters(), 5.0)
                q_opt.step()
                ep_loss += loss.item() * len(b_x)
            q_sched.step()
            last_q_loss = ep_loss / len(x_coupled_tr)

        # 6. Continuous daily OOF inference on holdout_k_matched
        df_oof_k = _continuous_inference_for_catchments(
            catchment_ids=holdout_k_matched,
            dyn_mats=dyn_mats_k,
            stat_df=stat_ho_k,
            dates_str=dates_str,
            tcn_model=tcn_k,
            gat_emb=gat_emb_ho,
            gid_to_gat_idx=gid_to_ho_g,
            q_model=q_k,
            target_mean=target_mean_k,
            target_std=target_std_k,
            seq_len=64,
        )
        df_oof_k["oof_fold"] = fold_k
        df_oof_k.to_csv(fold_cache_file, index=False, compression="gzip")
        oof_parts.append(df_oof_k)

        elapsed_k = time.time() - f_start
        print(f"  [Fold {fold_k}] Done in {elapsed_k:.1f}s | Quantile Train Loss: {last_q_loss:.5f} | Saved {len(df_oof_k):,} rows.")
        fold_stats.append({
            "fold": fold_k,
            "n_train_catchments": len(train_k_ids),
            "n_holdout_matched": len(holdout_k_matched),
            "target_mean_k": target_mean_k,
            "target_std_k": target_std_k,
            "tcn_final_train_mse": last_tcn_loss,
            "quantile_final_train_loss": last_q_loss,
            "elapsed_sec": round(elapsed_k, 1),
        })

    oof_all = pd.concat(oof_parts, ignore_index=True).sort_values(["gauge_id", "date"]).reset_index(drop=True)
    oof_out_path = cache_dir / "oof_train_forecasts_1980_2020.csv.gz"
    oof_all.to_csv(oof_out_path, index=False, compression="gzip")
    print(f"\nSaved combined OOF train forecasts: {len(oof_all):,} rows -> {oof_out_path}")

    # -------------------------------------------------------------------------
    # PART 2: FROZEN OPTION B CONTINUOUS INFERENCE FOR VAL, TEST, AND 5 DEMO
    # -------------------------------------------------------------------------
    print("\n--- Running Frozen Option B Inference for Val (14), Test (3), and Demo (5) ---")
    tcn_ckpt = torch.load(REPO_ROOT / "models" / "regional_tcn" / "regional_tcn_best.pt", map_location="cpu", weights_only=False)
    tcn_frozen = RegionalTCN()
    tcn_frozen.load_state_dict(tcn_ckpt["model_state_dict"])
    tcn_frozen.eval()
    target_mean = float(tcn_ckpt["target_mean"])
    target_std = float(tcn_ckpt["target_std"])

    gat_frozen = RiverGAT(GATConfig(spatial_embedding_dim=64))
    gat_frozen.load_state_dict(torch.load(REPO_ROOT / "models" / "gat" / "river_gat_encoder.pt", map_location="cpu", weights_only=False))
    gat_frozen.eval()

    q_ckpt = torch.load(REPO_ROOT / "models" / "quantile" / "option_b_quantile_head_best.pt", map_location="cpu", weights_only=False)
    q_frozen = QuantileHead(input_dim=192, hidden_dim=256, num_blocks=4, dropout=0.10, quantiles=(0.10, 0.50, 0.90), positive_output=False)
    q_frozen.load_state_dict(q_ckpt["model_state_dict"])
    q_frozen.eval()

    node_scaler_global = joblib.load(REPO_ROOT / "data" / "processed" / "scalers" / "graph_node_scaler.joblib")
    edge_scaler_global = joblib.load(REPO_ROOT / "models" / "gat" / "edge_scaler.joblib")
    global_dyn_stats = {c: (preproc_global.dynamic_params[c]["mean"], preproc_global.dynamic_params[c]["std"]) for c in PHYSICAL_FORCING_COLS}

    static_global_df = load_static_attributes(catchment_ids=matched_val_ids + matched_test_ids + demo_ids)
    dyn_mats_global = {
        gid: _build_dynamic_matrix(forcings_cache[gid], global_dyn_stats)
        for gid in (matched_val_ids + matched_test_ids + demo_ids)
    }

    # Validation graph (all 36 val nodes -> extract 14 matched)
    nodes_val_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "graph" / "nodes_val.csv", dtype={"gauge_id": str})
    nodes_val_df["gauge_id"] = nodes_val_df["gauge_id"].map(normalize_catchment_id)
    edges_val_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "graph" / "edges_val.csv", dtype={"source_gauge": str, "target_gauge": str})
    edges_val_df["source_gauge"] = edges_val_df["source_gauge"].map(normalize_catchment_id)
    edges_val_df["target_gauge"] = edges_val_df["target_gauge"].map(normalize_catchment_id)
    x_v, ei_v, ea_v, gid_to_v = _build_subgraph_tensors(
        nodes_val_df, edges_val_df, nodes_val_df["gauge_id"].tolist(), node_scaler_global, edge_scaler_global, fit_scalers=False
    )
    with torch.no_grad():
        gat_emb_val = gat_frozen(x_v, ei_v, ea_v)
    df_val_preds = _continuous_inference_for_catchments(
        matched_val_ids, dyn_mats_global, static_global_df, dates_str, tcn_frozen, gat_emb_val, gid_to_v, q_frozen, target_mean, target_std
    )
    df_val_preds.to_csv(cache_dir / "val_forecasts_1980_2020.csv.gz", index=False, compression="gzip")
    print(f"Saved Val (14 matched) 1980-2020 forecasts: {len(df_val_preds):,} rows")

    # Test graph (all 37 test nodes -> extract 3 matched for 1980-2020 evaluation)
    nodes_test_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "graph" / "nodes_test.csv", dtype={"gauge_id": str})
    nodes_test_df["gauge_id"] = nodes_test_df["gauge_id"].map(normalize_catchment_id)
    edges_test_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "graph" / "edges_test.csv", dtype={"source_gauge": str, "target_gauge": str})
    edges_test_df["source_gauge"] = edges_test_df["source_gauge"].map(normalize_catchment_id)
    edges_test_df["target_gauge"] = edges_test_df["target_gauge"].map(normalize_catchment_id)
    x_te, ei_te, ea_te, gid_to_te = _build_subgraph_tensors(
        nodes_test_df, edges_test_df, nodes_test_df["gauge_id"].tolist(), node_scaler_global, edge_scaler_global, fit_scalers=False
    )
    with torch.no_grad():
        gat_emb_te = gat_frozen(x_te, ei_te, ea_te)
    df_test_preds = _continuous_inference_for_catchments(
        matched_test_ids, dyn_mats_global, static_global_df, dates_str, tcn_frozen, gat_emb_te, gid_to_te, q_frozen, target_mean, target_std
    )
    df_test_preds.to_csv(cache_dir / "test_matched_forecasts_1980_2020.csv.gz", index=False, compression="gzip")
    print(f"Saved Test (3 matched Narmada) 1980-2020 forecasts: {len(df_test_preds):,} rows")

    # 5 Operational Ungauged Demo Catchments (isolated self-loop nodes; standardized 0.0 fallback for missing HydroRIVERS fields)
    cg_df = pd.read_csv(REPO_ROOT / "data" / "processed" / "catchment_groups.csv", dtype={"gauge_id": str})
    cg_df["gauge_id"] = cg_df["gauge_id"].map(normalize_catchment_id)
    demo_meta = cg_df[cg_df["gauge_id"].isin(demo_ids)].set_index("gauge_id")
    # Build scaled node matrix: UPLAND_SKM approximated by cwc_area where available, remaining unmapped reach fields set to 0.0 (train mean)
    demo_x_scaled = np.zeros((len(demo_ids), len(NODE_COLS)), dtype=np.float32)
    upland_mean = float(node_scaler_global.mean_[0])
    upland_std = float(node_scaler_global.scale_[0])
    for idx_d, gid in enumerate(demo_ids):
        cwc_area = float(demo_meta.loc[gid, "cwc_area"])
        demo_x_scaled[idx_d, 0] = (cwc_area - upland_mean) / upland_std
    ei_demo = torch.empty((2, 0), dtype=torch.long)
    ea_demo = torch.empty((0, len(EDGE_COLS)), dtype=torch.float32)
    gid_to_demo = {gid: i for i, gid in enumerate(demo_ids)}
    with torch.no_grad():
        gat_emb_demo = gat_frozen(torch.tensor(demo_x_scaled), ei_demo, ea_demo)
    df_demo_preds = _continuous_inference_for_catchments(
        demo_ids, dyn_mats_global, static_global_df, dates_str, tcn_frozen, gat_emb_demo, gid_to_demo, q_frozen, target_mean, target_std
    )
    df_demo_preds.to_csv(cache_dir / "demo_forecasts_1980_2020.csv.gz", index=False, compression="gzip")
    print(f"Saved Demo (5 operational ungauged) 1980-2020 forecasts: {len(df_demo_preds):,} rows")

    meta_out = {
        "total_duration_sec": round(time.time() - t0, 1),
        "oof_folds": fold_stats,
        "oof_train_rows": int(len(oof_all)),
        "val_rows": int(len(df_val_preds)),
        "test_matched_rows": int(len(df_test_preds)),
        "demo_rows": int(len(df_demo_preds)),
        "demo_gat_note": "5 operational demo catchments lack HydroRIVERS IDs in id_mapping.csv; UPLAND_SKM uses cwc_area and remaining reach descriptors default to training mean (0.0 standardized) with zero upstream edges.",
    }
    with open(cache_dir / "oof_generation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    print(f"\nALL STAGE 4 FORECASTS COMPLETE in {meta_out['total_duration_sec']}s.")


if __name__ == "__main__":
    main()
