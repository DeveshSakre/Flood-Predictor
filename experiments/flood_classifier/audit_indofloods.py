"""
Stage 1–3 Audit Script: INDOFLOODS Dataset Audit, Multi-Criteria Station Matching,
Record Comparability Verification, Label Eligibility Summary, and 5-Fold OOF Checks.

Does NOT run expensive model training. Produces audit reports and metadata tables
for user review prior to OOF discharge-forecast generation and classifier training.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.flood_classifier.dataset import (
    load_indofloods_tables,
    match_indofloods_to_camels,
    compare_indofloods_vs_camels_records,
)
from src.flood_classifier.label_generation import (
    build_daily_flood_labels,
    summarize_label_counts,
)
from src.flood_classifier.folds import (
    assign_hydrological_oof_folds,
    verify_fold_independence,
)


def main() -> None:
    print("=" * 80)
    print("INDOFLOODS DATASET AUDIT, MATCHING, LABEL SUMMARY & OOF FOLD VERIFICATION")
    print("=" * 80)

    indo_dir = REPO_ROOT / "data" / "raw" / "INDOFLOODS_dataset"
    camels_flow_file = REPO_ROOT / "data" / "raw" / "CAMELS_IND_All_Catchments" / "streamflow_timeseries" / "streamflow_observed.csv"
    groups_file = REPO_ROOT / "data" / "processed" / "catchment_groups.csv"
    train_meta_file = REPO_ROOT / "data" / "processed" / "candidate_source_catchments.csv"
    id_map_file = REPO_ROOT / "data" / "processed" / "id_mapping.csv"
    edges_train_file = REPO_ROOT / "data" / "processed" / "graph" / "edges_train.csv"

    tables = load_indofloods_tables(indo_dir)
    meta_df = tables["metadata"]
    events_df = tables["events"]
    camels_groups = pd.read_csv(groups_file, dtype={"gauge_id": str})
    camels_flow = pd.read_csv(camels_flow_file)

    # 1. Multi-criteria station matching
    matched_df = match_indofloods_to_camels(meta_df, events_df, camels_groups, max_dist_km=5.0)
    matching_out = REPO_ROOT / "data" / "processed" / "indofloods_camels_matching.csv"
    matched_df.to_csv(matching_out, index=False)
    print(f"Saved multi-criteria station matching to {matching_out}")
    print("Match confidence counts:\n", matched_df["match_confidence"].value_counts().to_string())

    elig = matched_df[matched_df["match_eligible_for_supervised"]]
    print(f"\nEligible matched INDOFLOODS gauges (HIGH/MEDIUM): {len(elig)} -> {elig['camels_gauge_id'].nunique()} unique CAMELS catchments")
    print(elig.groupby(["camels_status", "match_confidence"])["camels_gauge_id"].nunique().to_string())

    # 2. Cross-dataset record comparability check
    comp_df = compare_indofloods_vs_camels_records(matched_df, events_df, camels_flow)
    comp_out = REPO_ROOT / "data" / "processed" / "indofloods_camels_record_comparability.csv"
    comp_df.to_csv(comp_out, index=False)
    print(f"\nSaved record comparability check to {comp_out}")
    print(
        f"Median event-day obs overlap with CAMELS-IND: {comp_df['obs_overlap_pct'].median():.1f}% | "
        f"Median peak Q correlation (gauges w/ >=3 peaks): {comp_df['peak_discharge_corr'].median():.4f} | "
        f"Median CAMELS/INDOFLOODS peak ratio: {comp_df['median_camels_to_indo_peak_ratio'].median():.3f}"
    )

    # 3. Daily flood/non-flood label generation & summary (1980-2020)
    labels_df = build_daily_flood_labels(
        matched_df=matched_df,
        events_df=events_df,
        camels_flow_df=camels_flow,
        start_date="1980-01-01",
        end_date="2020-12-31",
        boundary_buffer_days=1,
    )
    label_summary = summarize_label_counts(labels_df)
    print("\nDaily Label Summary (1980-2020, +/-1d boundary buffer):")
    print(label_summary.to_string(index=False))

    # Also summarize 1999-10-01..2009-09-30 for HELD_OUT_GAUGED_TEST
    test_99_09 = labels_df[
        (labels_df["partition_status"] == "HELD_OUT_GAUGED_TEST")
        & (labels_df["date"] >= "1999-10-01")
        & (labels_df["date"] <= "2009-09-30")
    ]
    test_99_sum = summarize_label_counts(test_99_09)
    print("\nHELD_OUT_GAUGED_TEST Label Summary (1999-10-01 to 2009-09-30):")
    print(test_99_sum.to_string(index=False))

    # 4. 5-Fold OOF assignment & leakage checks
    train_meta = pd.read_csv(train_meta_file, dtype={"gauge_id": str})
    id_map = pd.read_csv(id_map_file, dtype={"standard_gauge_id": str})
    edges_train = pd.read_csv(edges_train_file)

    folds_df = assign_hydrological_oof_folds(train_meta, matched_df, id_map, n_folds=5)
    folds_out = REPO_ROOT / "data" / "processed" / "oof_fold_assignments.csv"
    folds_df.to_csv(folds_out, index=False)

    fold_audit = verify_fold_independence(folds_df, edges_train, proximity_km=10.0)
    audit_json_out = REPO_ROOT / "data" / "processed" / "oof_fold_leakage_audit.json"
    with open(audit_json_out, "w", encoding="utf-8") as f:
        json.dump(fold_audit, f, indent=2)

    print(f"\nSaved 5-fold assignment to {folds_out} | All leakage checks passed: {fold_audit['all_checks_passed']}")
    print(pd.DataFrame(fold_audit["fold_summary"]).to_string(index=False))

    # 5. Write formal markdown audit report
    report_path = REPO_ROOT / "reports" / "indofloods_audit_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    n_high = int((matched_df["match_confidence"] == "HIGH").sum())
    n_med = int((matched_df["match_confidence"] == "MEDIUM").sum())
    n_low = int((matched_df["match_confidence"] == "LOW").sum())
    n_unm = int((matched_df["match_confidence"] == "UNMATCHED").sum())

    md = [
        "# INDOFLOODS Dataset Audit, Station Matching & OOF Fold Verification Report",
        "",
        "**Database:** `data/raw/INDOFLOODS_dataset/` (Kuntla & Saharia, 2025, *BAMS*)",
        "**Verification Status:** Audit, Multi-Criteria Station Matching, Record Comparability & 5-Fold Leakage Checks Complete",
        "",
        "---",
        "",
        "## 1. INDOFLOODS Dataset Inventory",
        f"- **Total Gauge Metadata Entries:** `{len(meta_df)}` (`{(meta_df['Privacy'] == 'Open').sum()}` Open, `{(meta_df['Privacy'] == 'Restricted').sum()}` Restricted Ganga/Brahmaputra)",
        f"- **Total Flood Events:** `{len(events_df):,}` across `{events_df['GaugeID'].nunique()}` Open gauges (`{events_df['Start Date'].min().strftime('%Y-%m-%d')}` to `{events_df['End Date'].max().strftime('%Y-%m-%d')}`)",
        f"- **Events in CAMELS-IND Horizon (1980–2020):** `{int(((events_df['Start Date'] >= '1980-01-01') & (events_df['End Date'] <= '2020-12-31')).sum()):,}`",
        "- **Thresholds:** Official CWC `Warning Level` and `Danger Level` in `metadata_indofloods.csv` are **water stage in meters (m)**, not volumetric discharge (m³/s).",
        "- **Non-Flood Observations:** Not shipped directly; constructed via strict observation-coverage gating against CAMELS-IND `streamflow_observed.csv` and INDOFLOODS `[Start_date, End_date]`.",
        "",
        "---",
        "",
        "## 2. Multi-Criteria CAMELS-IND Station Matching (`indofloods_camels_matching.csv`)",
        "Stations were verified on coordinate proximity, station name similarity, river/tributary similarity, basin consistency, drainage area agreement, and ambiguity/duplicate flags:",
        f"- **HIGH confidence:** `{n_high}` INDOFLOODS gauges",
        f"- **MEDIUM confidence:** `{n_med}` INDOFLOODS gauges",
        f"- **LOW confidence (excluded):** `{n_low}` INDOFLOODS gauges",
        f"- **UNMATCHED (Restricted or > 5 km):** `{n_unm}` INDOFLOODS gauges",
        f"- **Duplicate CAMELS entries merged by union:** `13010` (`gauge-636` & `gauge-562`) and `14012` (`gauge-208` & `gauge-294`).",
        "",
        "### Eligible Matches (`HIGH` + `MEDIUM`) by Partition",
        elig.groupby(["camels_status", "match_confidence"])["camels_gauge_id"].nunique().to_frame("unique_camels_catchments").to_markdown(),
        "",
        "---",
        "",
        "## 3. Cross-Dataset Hydrological Comparability (`indofloods_camels_record_comparability.csv`)",
        f"- **Catchments compared:** `{len(comp_df)}` eligible matched gauges",
        f"- **Median event-day observation overlap with CAMELS-IND `streamflow_observed.csv`:** `{comp_df['obs_overlap_pct'].median():.2f}%`",
        f"- **Median Peak Discharge correlation (`Peak Discharge Q (cumec)` vs CAMELS-IND daily max within ±1d):** `{comp_df['peak_discharge_corr'].median():.4f}`",
        f"- **Median CAMELS daily / INDOFLOODS peak discharge ratio:** `{comp_df['median_camels_to_indo_peak_ratio'].median():.3f}`",
        "",
        "---",
        "",
        "## 4. Daily Label Summary (1980–2020, ±1-Day Boundary Buffer, Max Event Duration ≤ 60d)",
        "- Events > 60 days (1.24% of events, e.g., 2,531–11,147d datum-shifted records at `Musiri` and `Yelli`) are excluded (`EXCLUDED_ANOMALOUS_DURATION`, `y_flood=-1`) from both positive and negative sets.",
        label_summary.to_markdown(index=False),
        "",
        "### Held-Out Test Split (`1999-10-01` to `2009-09-30` Comparison Window)",
        test_99_sum.to_markdown(index=False),
        "",
        "> [!WARNING]",
        "> **Geographical Limitation of Held-Out Test Evaluation:** Only **3 matched Narmada catchments** (`12004`, `12020`, `12026`) out of the 37 test catchments have INDOFLOODS ground-truth event labels (`0` Mahanadi test catchments match). Over `1999–2009`, those 3 catchments contain only **11 flood events (15 flood days)**. Both `1980–2020` (`67` events / `135` flood days) and `1999–2009` must be reported separately with event-level counts and metric uncertainty, without claiming pan-India generalization.",
        "",
        "---",
        "",
        "## 5. 5-Fold Basin-Grouped OOF Assignment & Leakage Verification",
        f"- **Gauge ID overlap across folds:** `{fold_audit['gauge_overlap_count']}`",
        f"- **Shared `river_basin` across folds:** `{len(fold_audit['shared_river_basins'])}`",
        f"- **Shared `connectivity_group` across folds:** `{len(fold_audit['shared_connectivity_groups'])}`",
        f"- **Shared HydroBASINS `MAIN_BAS` across folds:** `{len(fold_audit['shared_main_bas'])}`",
        f"- **Cross-fold directed river edges (`edges_train.csv`):** `{fold_audit['cross_fold_edges_count']}`",
        f"- **Cross-fold station pairs < 10 km:** `{fold_audit['close_cross_fold_pairs_count']}`",
        f"- **ALL HYDROLOGICAL INDEPENDENCE CHECKS PASSED:** `{fold_audit['all_checks_passed']}`",
        "",
        pd.DataFrame(fold_audit["fold_summary"]).to_markdown(index=False),
        "",
        "> [!IMPORTANT]",
        "> **Fold-Isolated Preprocessing & Model Rule for OOF Training:** Because `data/processed/scalers/` and `models/gat/river_gat_encoder.pt` were previously fitted across all 169 training catchments, the upcoming OOF training pipeline will fit fold-specific dynamic/static/node/edge scalers, fold-specific `RiverGAT` weights, fold-specific `RegionalTCN` weights, and fold-specific `QuantileHead` weights strictly on each fold's 4 training folds before predicting on the held-out fold.",
    ]

    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"Saved audit report to {report_path}")


if __name__ == "__main__":
    main()
