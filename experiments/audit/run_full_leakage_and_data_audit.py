"""
Phases 4, 5, 7, & 8 Automated Data, Leakage, Split, Graph, and INDOFLOODS Audit.

Runs read-only integrity checks across:
- Train/Val/Test/Demo catchment partitions (169 / 36 / 37 / 5)
- 5-fold OOF assignment disjointness
- River graph node and edge partition isolation
- Static feature anti-leakage (zero observed flow / target signatures)
- INDOFLOODS-to-CAMELS-IND matching, basin breakdown, and Narmada exclusion
- Strict t-1 feature causality check (zero unlagged day-t meteorological columns)
- External NWP availability status documentation

Saves results to: results/audit/comprehensive_audit_results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.loaders import load_split_catchment_ids, load_static_attributes
from src.flood_classifier.feature_builder import NWP_FORECAST_REQUIREMENTS, get_classifier_feature_columns


def run_full_audit() -> Dict[str, Any]:
    data_dir = REPO_ROOT / "data" / "processed"
    raw_dir = REPO_ROOT / "data" / "raw"

    splits = load_split_catchment_ids()
    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])
    demo_set = set(splits["ungauged_demo"])

    split_check = {
        "counts": {
            "source_train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
            "ungauged_demo": len(demo_set),
        },
        "overlaps": {
            "train_val": len(train_set & val_set),
            "train_test": len(train_set & test_set),
            "train_demo": len(train_set & demo_set),
            "val_test": len(val_set & test_set),
            "val_demo": len(val_set & demo_set),
            "test_demo": len(test_set & demo_set),
        },
        "all_disjoint": (
            len(train_set & val_set) == 0
            and len(train_set & test_set) == 0
            and len(val_set & test_set) == 0
            and len((train_set | val_set | test_set) & demo_set) == 0
        ),
    }

    # OOF Fold Audit
    folds_df = pd.read_csv(data_dir / "oof_fold_assignments.csv", dtype={"gauge_id": str})
    folds_df["gauge_id"] = folds_df["gauge_id"].str.zfill(5)
    oof_ids = set(folds_df["gauge_id"])
    fold_counts = folds_df["oof_fold"].value_counts().sort_index().to_dict()
    oof_check = {
        "total_assigned": int(len(folds_df)),
        "unique_catchments": int(len(oof_ids)),
        "matches_source_train_exact": oof_ids == train_set,
        "overlap_with_val": len(oof_ids & val_set),
        "overlap_with_test": len(oof_ids & test_set),
        "overlap_with_demo": len(oof_ids & demo_set),
        "fold_sizes": {int(k): int(v) for k, v in fold_counts.items()},
    }

    # Graph Partition Isolation Audit
    graph_dir = data_dir / "graph"
    graph_nodes = {}
    graph_edges_valid = True
    for split_name in ["train", "val", "test"]:
        ndf = pd.read_csv(graph_dir / f"nodes_{split_name}.csv", dtype={"gauge_id": str})
        ndf["gauge_id"] = ndf["gauge_id"].str.zfill(5)
        nset = set(ndf["gauge_id"])
        graph_nodes[split_name] = nset

        edf = pd.read_csv(graph_dir / f"edges_{split_name}.csv")
        if len(edf) > 0:
            src = set(edf["source_gauge"].astype(str).str.zfill(5))
            dst = set(edf["target_gauge"].astype(str).str.zfill(5))
            if not (src.issubset(nset) and dst.issubset(nset)):
                graph_edges_valid = False

    graph_check = {
        "node_counts": {k: len(v) for k, v in graph_nodes.items()},
        "matches_partition_ids": (
            graph_nodes["train"] == train_set
            and graph_nodes["val"] == val_set
            and graph_nodes["test"] == test_set
        ),
        "node_overlaps": {
            "train_val": len(graph_nodes["train"] & graph_nodes["val"]),
            "train_test": len(graph_nodes["train"] & graph_nodes["test"]),
            "val_test": len(graph_nodes["val"] & graph_nodes["test"]),
        },
        "edges_strictly_intra_partition": graph_edges_valid,
    }

    # Static Attribute Leakage Audit
    static_df = load_static_attributes(catchment_ids=sorted(test_set))
    benign_land_dam_cols = {"flooded_veg_frac", "flood_frac", "overflow_frac"}
    suspicious_static = [
        c for c in static_df.columns
        if c not in benign_land_dam_cols
        and any(tok in c.lower() for tok in ["streamflow", "observed_flow", "q_mean", "q95", "q98", "y_true", "y_flood", "runoff_ratio", "bfi"])
    ]
    static_check = {
        "num_static_features": int(static_df.shape[1]),
        "any_discharge_or_flood_columns": suspicious_static,
        "benign_dam_and_wetland_fraction_cols": sorted(benign_land_dam_cols & set(static_df.columns)),
        "zero_static_target_leakage": len(suspicious_static) == 0,
    }

    # INDOFLOODS Matching & Narmada Exclusion Audit
    match_df = pd.read_csv(data_dir / "indofloods_camels_matching.csv", dtype={"camels_gauge_id": str})
    match_df["camels_gauge_id"] = match_df["camels_gauge_id"].str.zfill(5)
    elig = match_df[match_df["match_eligible_for_supervised"]].copy()

    cg_df = pd.read_csv(data_dir / "catchment_groups.csv", dtype={"gauge_id": str})
    cg_df["gauge_id"] = cg_df["gauge_id"].str.zfill(5)
    elig = elig.merge(cg_df[["gauge_id", "river_basin"]], left_on="camels_gauge_id", right_on="gauge_id", how="left")

    train_narmada = sorted(elig[(elig["camels_status"] == "SOURCE_GAUGED_TRAIN") & (elig["river_basin"] == "Narmada")]["camels_gauge_id"].tolist())
    val_narmada = sorted(elig[(elig["camels_status"] == "HELD_OUT_GAUGED_VAL") & (elig["river_basin"] == "Narmada")]["camels_gauge_id"].tolist())
    test_narmada = sorted(elig[(elig["camels_status"] == "HELD_OUT_GAUGED_TEST") & (elig["river_basin"] == "Narmada")]["camels_gauge_id"].tolist())

    indofloods_raw_dir = raw_dir / "INDOFLOODS_dataset"
    indofloods_check = {
        "total_matched_rows": int(len(match_df)),
        "eligible_supervised_catchments": int(len(elig)),
        "eligible_by_split": elig["camels_status"].value_counts().to_dict(),
        "eligible_by_basin": elig.groupby(["camels_status", "river_basin"]).size().to_dict(),
        "narmada_test_ids": test_narmada,
        "narmada_test_in_train_or_val": sorted(set(test_narmada) & (train_set | val_set)),
        "other_narmada_in_train": train_narmada,
        "other_narmada_in_val": val_narmada,
        "demo_ids_in_eligible_supervised": sorted(set(elig["camels_gauge_id"]) & demo_set),
        "raw_indofloods_present": indofloods_raw_dir.exists(),
    }
    # Convert tuple keys in dict to readable strings
    indofloods_check["eligible_by_basin"] = {f"{k[0]}__{k[1]}": int(v) for k, v in indofloods_check["eligible_by_basin"].items()}

    # Feature Leakage Audit (Strict t-1 vs Same-Day Benchmark)
    strict_bundle = joblib.load(REPO_ROOT / "models" / "flood_classifier_strict_t1" / "best_strict_t1_bundle.joblib")
    sameday_bundle = joblib.load(REPO_ROOT / "models" / "flood_classifier" / "best_classifier_bundle.joblib")
    strict_cols = list(strict_bundle["feature_cols"])
    sameday_cols = list(sameday_bundle["feature_cols"])
    expected_strict = get_classifier_feature_columns(include_regional_ratio=True, forcing_lag_days=1)

    unlagged_met_tokens = [
        "prcp(mm/day)", "prcp_roll_3d_sum", "prcp_roll_7d_sum", "prcp_roll_14d_sum",
        "tmax(C)", "tmin(C)", "rel_hum(%)", "pet_gleam(mm/day)",
        "sm_lvl1(kg/m2)", "sm_lvl2(kg/m2)", "sm_lvl3(kg/m2)", "sm_lvl4(kg/m2)",
    ]
    violating_strict = [c for c in strict_cols if c in unlagged_met_tokens]
    present_sameday_unlagged = [c for c in sameday_cols if c in unlagged_met_tokens]

    feature_audit = {
        "strict_t1_feature_count": len(strict_cols),
        "strict_t1_matches_expected_order": strict_cols == expected_strict,
        "strict_t1_unlagged_day_t_met_violations": violating_strict,
        "strict_t1_zero_day_t_weather_leakage": len(violating_strict) == 0,
        "sameday_benchmark_feature_count": len(sameday_cols),
        "sameday_benchmark_unlagged_day_t_met_cols": present_sameday_unlagged,
        "nwp_local_archive_present": any("nwp" in p.name.lower() or "gefs" in p.name.lower() for p in raw_dir.glob("*")),
        "nwp_operational_blocker": (
            "No local 1980-2020 daily gridded NWP reforecast archive exists under data/raw/. "
            "Historical NOAA GEFSv12 (2000-2019, s3://noaa-gefs-retrospective/) and NCAR GFS ds084.1 "
            "require large external GRIB extraction and only partially cover the 1980-2020 record (none pre-2000). "
            "Therefore, the operational deployable model is strict t-1 causal inference."
        ),
        "nwp_required_variables": list(NWP_FORECAST_REQUIREMENTS.keys()),
    }

    audit = {
        "splits": split_check,
        "oof_folds": oof_check,
        "graph_isolation": graph_check,
        "static_attributes": static_check,
        "indofloods_matching": indofloods_check,
        "feature_causality_and_nwp": feature_audit,
    }

    out_dir = REPO_ROOT / "results" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "comprehensive_audit_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print("Audit Summary:")
    print(f"  All splits disjoint: {split_check['all_disjoint']} -> {split_check['counts']}")
    print(f"  OOF exact match to train (169): {oof_check['matches_source_train_exact']} | val/test overlap: {oof_check['overlap_with_val']}/{oof_check['overlap_with_test']}")
    print(f"  Graph partition isolation: nodes match={graph_check['matches_partition_ids']}, intra-edges={graph_check['edges_strictly_intra_partition']}")
    print(f"  Static attributes ({static_check['num_static_features']}) zero leakage: {static_check['zero_static_target_leakage']}")
    print(f"  INDOFLOODS eligible: {indofloods_check['eligible_by_split']} | Narmada in train/val: train={train_narmada}, val={val_narmada}")
    print(f"  Strict t-1 zero day-t weather leakage: {feature_audit['strict_t1_zero_day_t_weather_leakage']} ({len(strict_cols)} features)")
    print(f"  Saved audit report to {out_path}")
    return audit


if __name__ == "__main__":
    run_full_audit()
