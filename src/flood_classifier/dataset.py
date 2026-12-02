"""
INDOFLOODS dataset loading, multi-criteria CAMELS-IND station matching,
and cross-dataset hydrological record comparability checks.

Station matching explicitly verifies:
1. Geographic coordinate proximity (Haversine km)
2. Station name similarity
3. River / tributary name similarity
4. Basin consistency
5. CWC drainage area agreement
6. Ambiguous / duplicate / multi-candidate flags and matching confidence tiers.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.flood_risk.thresholds import normalize_catchment_id


def _clean_text(text: object) -> str:
    if pd.isna(text):
        return ""
    s = str(text).lower().strip()
    s = re.sub(r"[^a-z0-9\s/]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _name_similarity(a: object, b: object) -> float:
    sa = _clean_text(a)
    sb = _clean_text(b)
    if not sa or not sb:
        return 0.0
    if sa == sb:
        return 1.0
    if sa in sb or sb in sa:
        return 0.90
    return float(SequenceMatcher(None, sa, sb).ratio())


def _river_similarity(indo_river: object, camels_river: object) -> float:
    ra = _clean_text(indo_river)
    rb = _clean_text(camels_river)
    if not ra or not rb:
        return 0.0
    parts_a = [p.strip() for p in ra.split("/") if p.strip()]
    parts_b = [p.strip() for p in rb.split("/") if p.strip()]
    best = _name_similarity(ra, rb)
    for pa in parts_a:
        for pb in parts_b:
            best = max(best, _name_similarity(pa, pb))
    return float(best)


def _haversine_km(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r_earth = 6371.0
    phi1 = np.radians(lat1)
    lam1 = np.radians(lon1)
    phi2 = np.radians(lat2)
    lam2 = np.radians(lon2)
    dphi = phi2 - phi1
    dlam = lam2 - lam1
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_indofloods_tables(indo_dir: Union[str, Path]) -> Dict[str, pd.DataFrame]:
    """Load the core INDOFLOODS CSV tables from disk."""
    base = Path(indo_dir)
    if not base.exists():
        raise FileNotFoundError(f"INDOFLOODS directory not found: {base}")

    meta = pd.read_csv(base / "metadata_indofloods.csv")
    events = pd.read_csv(base / "floodevents_indofloods.csv")
    precip = pd.read_csv(base / "precipitation_variables_indofloods.csv")
    chars = pd.read_csv(base / "catchment_characteristics_indofloods.csv")

    events["GaugeID"] = events["EventID"].astype(str).str.rsplit("-", n=1).str[0]
    events["Start Date"] = pd.to_datetime(events["Start Date"], errors="coerce")
    events["End Date"] = pd.to_datetime(events["End Date"], errors="coerce")
    events["Peak Discharge Date"] = pd.to_datetime(events["Peak Discharge Date"], errors="coerce")
    meta["Start_date"] = pd.to_datetime(meta["Start_date"], errors="coerce")
    meta["End_date"] = pd.to_datetime(meta["End_date"], errors="coerce")

    return {
        "metadata": meta,
        "events": events,
        "precipitation": precip,
        "characteristics": chars,
    }


def match_indofloods_to_camels(
    meta_df: pd.DataFrame,
    events_df: pd.DataFrame,
    camels_groups_df: pd.DataFrame,
    max_dist_km: float = 5.0,
) -> pd.DataFrame:
    """
    Match INDOFLOODS stations to CAMELS-IND catchments using multi-criteria verification:
    coordinate proximity, station name, river name, basin consistency, and catchment area.
    Flags ambiguous and duplicate matches and documents confidence tiers.
    """
    cg = camels_groups_df.copy()
    cg["gauge_id"] = cg["gauge_id"].map(normalize_catchment_id)

    ev_counts = events_df.groupby("GaugeID").agg(
        n_events_total=("EventID", "count"),
        n_events_1980_2020=("Start Date", lambda s: int(((s >= "1980-01-01") & (s <= "2020-12-31")).sum())),
    ).reset_index()

    camels_lats = cg["lat"].to_numpy(dtype=np.float64)
    camels_lons = cg["lon"].to_numpy(dtype=np.float64)

    rows = []
    for _, mrow in meta_df.iterrows():
        gid_indo = str(mrow["GaugeID"])
        dists = _haversine_km(float(mrow["Latitude"]), float(mrow["Longitude"]), camels_lats, camels_lons)
        order = np.argsort(dists)
        best_idx = int(order[0])
        second_idx = int(order[1]) if len(order) > 1 else best_idx
        best_dist = float(dists[best_idx])
        second_dist = float(dists[second_idx])
        n_within_5km = int(np.sum(dists <= max_dist_km))

        crow = cg.iloc[best_idx]
        cid = str(crow["gauge_id"])

        station_sim = _name_similarity(mrow.get("Station", ""), crow.get("cwc_site_name", ""))
        river_sim = _river_similarity(
            mrow.get("River Name/ Tributory/ SubTributory", ""),
            crow.get("cwc_river", ""),
        )
        basin_indo = _clean_text(mrow.get("Basin", ""))
        basin_camels = _clean_text(crow.get("river_basin", ""))
        basin_match = bool(
            basin_indo == basin_camels
            or (basin_camels and basin_camels in basin_indo)
            or (basin_indo and basin_indo in basin_camels)
            or ("west flowing" in basin_indo and basin_camels in ("wfrs", "wfrn"))
            or ("east flowing" in basin_indo and basin_camels in ("efrs", "efrn"))
            or ("brahm" in basin_indo and "brahm" in basin_camels)
            or ("subarn" in basin_indo and "subern" in basin_camels)
        )

        indo_area = pd.to_numeric(mrow.get("Source Catchment Area", np.nan), errors="coerce")
        camels_area = pd.to_numeric(crow.get("cwc_area", np.nan), errors="coerce")
        if pd.notna(indo_area) and pd.notna(camels_area) and camels_area > 0:
            area_diff_pct = float(abs(indo_area - camels_area) / camels_area * 100.0)
        else:
            area_diff_pct = float("nan")

        privacy = str(mrow.get("Privacy", "")).strip()
        is_open = privacy.lower() == "open"
        nearby_alt = (n_within_5km > 1) and (second_dist <= 2.0)

        # Confidence assignment
        if (not is_open) or (best_dist > max_dist_km):
            confidence = "UNMATCHED"
            match_eligible = False
        elif (
            best_dist <= 1.0
            and (np.isnan(area_diff_pct) or area_diff_pct <= 10.0)
            and (station_sim >= 0.70 or river_sim >= 0.65)
            and basin_match
        ):
            confidence = "HIGH"
            match_eligible = True
        elif (
            best_dist <= 2.5
            and (np.isnan(area_diff_pct) or area_diff_pct <= 25.0)
            and (station_sim >= 0.55 or river_sim >= 0.50)
        ):
            confidence = "MEDIUM"
            match_eligible = True
        else:
            confidence = "LOW"
            match_eligible = False

        notes_parts = []
        if not is_open:
            notes_parts.append(f"Privacy={privacy} (no event records)")
        if best_dist > max_dist_km:
            notes_parts.append(f"Nearest CAMELS gauge is {best_dist:.1f} km away (> {max_dist_km} km)")
        if np.isnan(indo_area):
            notes_parts.append("INDOFLOODS Source Catchment Area missing")
        elif area_diff_pct > 15.0:
            notes_parts.append(f"Area mismatch {area_diff_pct:.1f}%")
        if nearby_alt:
            notes_parts.append(f"Multiple CAMELS candidates within 2 km (2nd at {second_dist:.2f} km)")
        if station_sim < 0.60 and best_dist <= max_dist_km:
            notes_parts.append(f"Low station name similarity ({station_sim:.2f})")

        rows.append(
            {
                "indo_gauge_id": gid_indo,
                "indo_station": mrow.get("Station", ""),
                "indo_river": mrow.get("River Name/ Tributory/ SubTributory", ""),
                "indo_basin": mrow.get("Basin", ""),
                "indo_privacy": privacy,
                "indo_start_date": mrow["Start_date"].strftime("%Y-%m-%d") if pd.notna(mrow["Start_date"]) else "",
                "indo_end_date": mrow["End_date"].strftime("%Y-%m-%d") if pd.notna(mrow["End_date"]) else "",
                "indo_streamflow_entries": int(mrow.get("Streamflow_Entries", 0)),
                "indo_area_km2": float(indo_area) if pd.notna(indo_area) else np.nan,
                "camels_gauge_id": cid if best_dist <= max_dist_km else "",
                "camels_site_name": crow.get("cwc_site_name", "") if best_dist <= max_dist_km else "",
                "camels_river": crow.get("cwc_river", "") if best_dist <= max_dist_km else "",
                "camels_basin": crow.get("river_basin", "") if best_dist <= max_dist_km else "",
                "camels_status": crow.get("target_status", "") if best_dist <= max_dist_km else "",
                "camels_area_km2": float(camels_area) if (best_dist <= max_dist_km and pd.notna(camels_area)) else np.nan,
                "dist_km": round(best_dist, 4),
                "station_name_sim": round(station_sim, 3),
                "river_name_sim": round(river_sim, 3),
                "basin_match": basin_match,
                "area_diff_pct": round(area_diff_pct, 2) if np.isfinite(area_diff_pct) else np.nan,
                "n_camels_within_5km": n_within_5km,
                "has_nearby_alt_camels": nearby_alt,
                "match_confidence": confidence,
                "match_eligible_for_supervised": match_eligible,
                "notes": "; ".join(notes_parts) if notes_parts else "Verified coordinate, name, river, and area match",
            }
        )

    matched = pd.DataFrame(rows).merge(
        ev_counts, left_on="indo_gauge_id", right_on="GaugeID", how="left"
    ).drop(columns=["GaugeID"])
    matched["n_events_total"] = matched["n_events_total"].fillna(0).astype(int)
    matched["n_events_1980_2020"] = matched["n_events_1980_2020"].fillna(0).astype(int)

    # Mark duplicate CAMELS matches among eligible stations
    valid_cids = matched["camels_gauge_id"] != ""
    dup_cids = set(matched.loc[valid_cids & matched.duplicated("camels_gauge_id", keep=False), "camels_gauge_id"])
    matched["is_duplicate_camels_match"] = matched["camels_gauge_id"].isin(dup_cids)
    dup_mask = matched["is_duplicate_camels_match"]
    matched.loc[dup_mask, "notes"] = matched.loc[dup_mask, "notes"] + "; Duplicate INDOFLOODS entry for same CAMELS gauge (union event windows)"

    return matched.sort_values(["match_confidence", "camels_status", "camels_gauge_id", "indo_gauge_id"]).reset_index(drop=True)


def compare_indofloods_vs_camels_records(
    matched_df: pd.DataFrame,
    events_df: pd.DataFrame,
    camels_flow_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Verify that INDOFLOODS flood events correspond to genuinely comparable station
    records in CAMELS-IND streamflow_observed.csv by comparing:
    1. Valid observation availability during INDOFLOODS event days
    2. Peak Discharge Q (cumec) agreement against CAMELS-IND daily observed discharge
       within +/- 1 day of Peak Discharge Date.
    """
    flow = camels_flow_df.copy()
    if "date" not in flow.columns:
        flow["date"] = pd.to_datetime(flow[["year", "month", "day"]])
    else:
        flow["date"] = pd.to_datetime(flow["date"])
    flow = flow.set_index("date")

    eligible = matched_df[matched_df["match_eligible_for_supervised"]].copy()
    records = []

    for camels_gid, grp in eligible.groupby("camels_gauge_id"):
        col_key = str(int(camels_gid))
        if col_key not in flow.columns:
            continue
        series = flow[col_key]
        indo_gids = grp["indo_gauge_id"].tolist()
        sub_ev = events_df[
            (events_df["GaugeID"].isin(indo_gids))
            & (events_df["Start Date"] >= "1980-01-01")
            & (events_df["End Date"] <= "2020-12-31")
        ]
        n_ev = len(sub_ev)
        peak_pairs = []
        ev_days_with_obs = 0
        ev_days_total = 0

        for _, ev in sub_ev.iterrows():
            dr = pd.date_range(ev["Start Date"], ev["End Date"])
            ev_days_total += len(dr)
            valid_in_ev = series.reindex(dr).notna().sum()
            ev_days_with_obs += int(valid_in_ev)

            pq = ev["Peak Discharge Q (cumec)"]
            pdate = ev["Peak Discharge Date"]
            if pd.notna(pq) and pd.notna(pdate):
                window = pd.date_range(pdate - pd.Timedelta(days=1), pdate + pd.Timedelta(days=1))
                c_vals = series.reindex(window).dropna()
                if not c_vals.empty:
                    # Compare against max daily flow in +/- 1 day window (handles instantaneous vs daily peak)
                    peak_pairs.append((float(pq), float(c_vals.max())))

        if len(peak_pairs) >= 3:
            indo_p = np.array([p[0] for p in peak_pairs])
            camels_p = np.array([p[1] for p in peak_pairs])
            corr = float(np.corrcoef(indo_p, camels_p)[0, 1]) if np.std(indo_p) > 0 and np.std(camels_p) > 0 else np.nan
            med_ratio = float(np.median(camels_p / np.maximum(indo_p, 1e-3)))
        else:
            corr = np.nan
            med_ratio = np.nan

        records.append(
            {
                "camels_gauge_id": camels_gid,
                "camels_status": grp["camels_status"].iloc[0],
                "indo_gauge_ids": ",".join(indo_gids),
                "n_events_1980_2020": n_ev,
                "event_days_total": ev_days_total,
                "event_days_with_camels_obs": ev_days_with_obs,
                "obs_overlap_pct": round(ev_days_with_obs / ev_days_total * 100.0, 2) if ev_days_total > 0 else np.nan,
                "n_peak_pairs_compared": len(peak_pairs),
                "peak_discharge_corr": round(corr, 4) if np.isfinite(corr) else np.nan,
                "median_camels_to_indo_peak_ratio": round(med_ratio, 3) if np.isfinite(med_ratio) else np.nan,
            }
        )

    return pd.DataFrame(records)
