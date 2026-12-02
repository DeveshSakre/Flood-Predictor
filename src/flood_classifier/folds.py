"""
Hydrologically isolated K-fold assignment and leakage verification for OOF training.

Partitions the 169 SOURCE_GAUGED_TRAIN catchments into K=5 folds while keeping
entire river basins, HydroRIVERS connected trees (connectivity_group), and
HydroBASINS MAIN_BAS macro-basins intact inside a single fold.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.flood_risk.thresholds import normalize_catchment_id


def _haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    r_earth = 6371.0
    phi = np.radians(lats)
    lam = np.radians(lons)
    dphi = phi[:, None] - phi[None, :]
    dlam = lam[:, None] - lam[None, :]
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi[:, None]) * np.cos(phi[None, :]) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign_hydrological_oof_folds(
    train_meta_df: pd.DataFrame,
    matched_df: pd.DataFrame,
    id_mapping_df: pd.DataFrame,
    n_folds: int = 5,
) -> pd.DataFrame:
    """
    Assign the 169 training catchments to `n_folds` hydrologically independent folds.

    Grouping key: `river_basin` (which strictly contains whole connectivity_group
    trees and MAIN_BAS systems in Peninsular India; verified below).
    Basin groups are greedily balanced by (n_matched_events, n_catchments).
    """
    df = train_meta_df.copy()
    df["gauge_id"] = df["gauge_id"].map(normalize_catchment_id)

    idm = id_mapping_df.copy()
    idm["gauge_id"] = idm["standard_gauge_id"].map(normalize_catchment_id)
    df = df.merge(idm[["gauge_id", "MAIN_BAS"]], on="gauge_id", how="left")

    elig = matched_df[matched_df["match_eligible_for_supervised"]].copy()
    ev_per_gid = elig.groupby("camels_gauge_id")["n_events_1980_2020"].sum().to_dict()
    df["indo_events_1980_2020"] = df["gauge_id"].map(lambda g: int(ev_per_gid.get(g, 0)))
    df["has_indo_match"] = df["gauge_id"].isin(ev_per_gid)

    # Aggregate by river_basin to keep entire basins/trees intact
    basin_stats = (
        df.groupby("river_basin")
        .agg(
            n_catchments=("gauge_id", "count"),
            n_matched=("has_indo_match", "sum"),
            n_events=("indo_events_1980_2020", "sum"),
        )
        .reset_index()
        .sort_values(["n_events", "n_catchments", "river_basin"], ascending=[False, False, True])
    )

    fold_loads: List[Tuple[int, int, int]] = [(0, 0, i) for i in range(n_folds)]  # (events, catchments, fold_id)
    basin_to_fold: Dict[str, int] = {}

    for _, brow in basin_stats.iterrows():
        # Pick fold with smallest (events, catchments) load
        fold_loads.sort(key=lambda x: (x[0], x[1], x[2]))
        ev_sum, c_sum, fid = fold_loads[0]
        bname = str(brow["river_basin"])
        basin_to_fold[bname] = fid
        fold_loads[0] = (ev_sum + int(brow["n_events"]), c_sum + int(brow["n_catchments"]), fid)

    df["oof_fold"] = df["river_basin"].map(basin_to_fold).astype(int)
    return df.sort_values(["oof_fold", "river_basin", "gauge_id"]).reset_index(drop=True)


def verify_fold_independence(
    folds_df: pd.DataFrame,
    edges_train_df: pd.DataFrame,
    proximity_km: float = 10.0,
) -> Dict[str, Any]:
    """
    Programmatically verify zero hydrological, topological, or proximity leakage
    between any two OOF folds.
    """
    gid_to_fold = dict(zip(folds_df["gauge_id"], folds_df["oof_fold"]))
    n_folds = int(folds_df["oof_fold"].nunique())

    # 1. Gauge ID disjointness
    unique_gids = folds_df["gauge_id"].nunique()
    gauge_overlap = len(folds_df) - unique_gids

    # 2. River basin overlap across folds
    basin_fold_counts = folds_df.groupby("river_basin")["oof_fold"].nunique()
    shared_basins = basin_fold_counts[basin_fold_counts > 1].index.tolist()

    # 3. Connectivity group overlap across folds
    conn_fold_counts = folds_df.groupby("connectivity_group")["oof_fold"].nunique()
    shared_conn = conn_fold_counts[conn_fold_counts > 1].index.tolist()

    # 4. MAIN_BAS overlap across folds
    main_bas_valid = folds_df.dropna(subset=["MAIN_BAS"])
    mb_fold_counts = main_bas_valid.groupby("MAIN_BAS")["oof_fold"].nunique()
    shared_main_bas = mb_fold_counts[mb_fold_counts > 1].index.tolist()

    # 5. Cross-fold directed river edges
    edges = edges_train_df.copy()
    edges["u"] = edges["source_gauge"].map(normalize_catchment_id)
    edges["v"] = edges["target_gauge"].map(normalize_catchment_id)
    cross_edges = []
    for _, erow in edges.iterrows():
        fu = gid_to_fold.get(erow["u"])
        fv = gid_to_fold.get(erow["v"])
        if fu is not None and fv is not None and fu != fv:
            cross_edges.append((erow["u"], erow["v"], int(fu), int(fv)))

    # 6. Cross-fold spatial proximity (< proximity_km)
    dists = _haversine_matrix(
        folds_df["lat"].to_numpy(dtype=np.float64),
        folds_df["lon"].to_numpy(dtype=np.float64),
    )
    fids = folds_df["oof_fold"].to_numpy()
    gids = folds_df["gauge_id"].to_numpy()
    close_cross_pairs = []
    n = len(folds_df)
    for i in range(n):
        for j in range(i + 1, n):
            if fids[i] != fids[j] and dists[i, j] < proximity_km:
                close_cross_pairs.append((str(gids[i]), str(gids[j]), round(float(dists[i, j]), 2)))

    fold_summary = (
        folds_df.groupby("oof_fold")
        .agg(
            n_catchments=("gauge_id", "count"),
            n_indo_matched=("has_indo_match", "sum"),
            n_indo_events_1980_2020=("indo_events_1980_2020", "sum"),
            basins=("river_basin", lambda s: ", ".join(sorted(s.unique()))),
        )
        .reset_index()
        .to_dict(orient="records")
    )

    all_passed = (
        gauge_overlap == 0
        and len(shared_basins) == 0
        and len(shared_conn) == 0
        and len(shared_main_bas) == 0
        and len(cross_edges) == 0
        and len(close_cross_pairs) == 0
    )

    return {
        "n_folds": n_folds,
        "total_train_catchments": len(folds_df),
        "gauge_overlap_count": int(gauge_overlap),
        "shared_river_basins": shared_basins,
        "shared_connectivity_groups": shared_conn,
        "shared_main_bas": [str(x) for x in shared_main_bas],
        "cross_fold_edges_count": len(cross_edges),
        "cross_fold_edges": cross_edges,
        "cross_fold_proximity_lt_km": proximity_km,
        "close_cross_fold_pairs_count": len(close_cross_pairs),
        "close_cross_fold_pairs": close_cross_pairs,
        "all_checks_passed": bool(all_passed),
        "fold_summary": fold_summary,
    }
