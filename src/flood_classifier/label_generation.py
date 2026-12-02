"""
Leakage-safe daily flood and non-flood label generation from INDOFLOODS events
and CAMELS-IND daily observation coverage.

Labeling Rules:
    y_flood = 1 (FLOOD):
        Date t lies inside the merged union of [Start Date, End Date] across
        matched INDOFLOODS events for that catchment.
    y_flood = 0 (NO_FLOOD):
        Date t lies outside all INDOFLOODS event windows AND outside the optional
        boundary buffer (+/- buffer_days), lies within the station's active
        INDOFLOODS monitoring span [min(Start_date), max(End_date)], AND has a
        valid non-null daily observation in CAMELS-IND streamflow_observed.csv.
    y_flood = -1 (EXCLUDED):
        Buffer days adjacent to events, days outside active INDOFLOODS reporting,
        or days with missing CAMELS-IND daily observations. Never silently set to 0.

Important: CAMELS-IND observed discharge is used ONLY to verify gauge reporting
availability for label eligibility (and downstream evaluation), NEVER as an input
feature to the classifier.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.flood_risk.thresholds import normalize_catchment_id


def build_daily_flood_labels(
    matched_df: pd.DataFrame,
    events_df: pd.DataFrame,
    camels_flow_df: pd.DataFrame,
    start_date: str = "1980-01-01",
    end_date: str = "2020-12-31",
    boundary_buffer_days: int = 1,
    max_event_duration_days: Optional[int] = 60,
    include_confidences: Tuple[str, ...] = ("HIGH", "MEDIUM"),
) -> pd.DataFrame:
    """
    Construct daily supervised flood labels for eligible matched CAMELS-IND catchments.

    Returns DataFrame with columns:
        catchment_id, date, partition_status, y_flood, label_status,
        flood_severity, event_ids
    where y_flood in {1, 0, -1}.

    Note on `max_event_duration_days`:
        INDOFLOODS contains rare multi-month/multi-year events (e.g. 2,531–11,147 days
        at Musiri/Yelli) caused by datum shifts relative to static warning levels.
        Events exceeding `max_event_duration_days` are marked EXCLUDED_ANOMALOUS_DURATION
        (-1) so they neither inflate FLOOD=1 nor get mislabeled as NO_FLOOD=0.
    """
    if boundary_buffer_days < 0:
        raise ValueError("boundary_buffer_days must be >= 0")

    eligible = matched_df[
        matched_df["match_eligible_for_supervised"]
        & matched_df["match_confidence"].isin(include_confidences)
    ].copy()

    flow = camels_flow_df.copy()
    if "date" not in flow.columns:
        flow["date"] = pd.to_datetime(flow[["year", "month", "day"]])
    else:
        flow["date"] = pd.to_datetime(flow["date"])
    flow = flow.sort_values("date").reset_index(drop=True)

    date_mask = (flow["date"] >= pd.Timestamp(start_date)) & (flow["date"] <= pd.Timestamp(end_date))
    dates = flow.loc[date_mask, "date"].reset_index(drop=True)
    n_days = len(dates)
    date_to_idx = {d: i for i, d in enumerate(dates)}

    all_records = []
    for camels_gid, grp in eligible.groupby("camels_gauge_id"):
        cid = normalize_catchment_id(camels_gid)
        col_key = str(int(cid))
        if col_key not in flow.columns:
            continue

        obs_valid = flow.loc[date_mask, col_key].notna().to_numpy()
        partition_status = str(grp["camels_status"].iloc[0])

        # Active INDOFLOODS reporting window across matched (potentially duplicate) entries
        active_mask = np.zeros(n_days, dtype=bool)
        for _, mrow in grp.iterrows():
            if int(mrow["indo_streamflow_entries"]) <= 0 and int(mrow["n_events_total"]) <= 0:
                continue
            s_dt = pd.to_datetime(mrow["indo_start_date"], errors="coerce")
            e_dt = pd.to_datetime(mrow["indo_end_date"], errors="coerce")
            if pd.notna(s_dt) and pd.notna(e_dt):
                active_mask |= ((dates >= s_dt) & (dates <= e_dt)).to_numpy()

        flood_mask = np.zeros(n_days, dtype=bool)
        severe_mask = np.zeros(n_days, dtype=bool)
        buffer_mask = np.zeros(n_days, dtype=bool)
        anom_mask = np.zeros(n_days, dtype=bool)
        ev_id_lists: List[List[str]] = [[] for _ in range(n_days)]

        indo_gids = grp["indo_gauge_id"].tolist()
        sub_ev = events_df[events_df["GaugeID"].isin(indo_gids)]
        for _, ev in sub_ev.iterrows():
            s_ev = ev["Start Date"]
            e_ev = ev["End Date"]
            if pd.isna(s_ev) or pd.isna(e_ev):
                continue
            raw_dur = int((e_ev - s_ev).days) + 1
            clipped_start = max(s_ev, dates.iloc[0])
            clipped_end = min(e_ev, dates.iloc[-1])

            if max_event_duration_days is not None and raw_dur > max_event_duration_days:
                if clipped_start <= clipped_end:
                    for d in pd.date_range(clipped_start, clipped_end):
                        idx = date_to_idx.get(d)
                        if idx is not None:
                            anom_mask[idx] = True
                continue

            if clipped_start <= clipped_end:
                is_severe = str(ev.get("Flood Type", "")).strip().lower() == "severe flood"
                ev_id = str(ev["EventID"])
                for d in pd.date_range(clipped_start, clipped_end):
                    idx = date_to_idx.get(d)
                    if idx is not None:
                        flood_mask[idx] = True
                        if is_severe:
                            severe_mask[idx] = True
                        ev_id_lists[idx].append(ev_id)

            if boundary_buffer_days > 0:
                b_start = max(s_ev - pd.Timedelta(days=boundary_buffer_days), dates.iloc[0])
                b_end = min(e_ev + pd.Timedelta(days=boundary_buffer_days), dates.iloc[-1])
                for d in pd.date_range(b_start, b_end):
                    idx = date_to_idx.get(d)
                    if idx is not None:
                        buffer_mask[idx] = True

        # Assign labels deterministically: FLOOD overrides buffer/active checks
        y_flood = np.full(n_days, -1, dtype=int)
        label_status = np.full(n_days, "EXCLUDED_UNKNOWN", dtype=object)

        non_flood_eligible = (~flood_mask) & (~anom_mask) & (~buffer_mask) & active_mask & obs_valid
        y_flood[non_flood_eligible] = 0
        label_status[non_flood_eligible] = "VALID_NON_FLOOD"

        buf_only = (~flood_mask) & (~anom_mask) & buffer_mask
        label_status[buf_only] = "EXCLUDED_BOUNDARY_BUFFER"

        anom_only = (~flood_mask) & anom_mask
        label_status[anom_only] = "EXCLUDED_ANOMALOUS_DURATION"

        out_win = (~flood_mask) & (~anom_mask) & (~buffer_mask) & (~active_mask)
        label_status[out_win] = "EXCLUDED_OUTSIDE_INDOFLOODS_WINDOW"

        miss_obs = (~flood_mask) & (~anom_mask) & (~buffer_mask) & active_mask & (~obs_valid)
        label_status[miss_obs] = "EXCLUDED_MISSING_CAMELS_OBS"

        y_flood[flood_mask] = 1
        label_status[flood_mask] = "VALID_FLOOD"

        severity = np.where(
            severe_mask,
            "Severe Flood",
            np.where(flood_mask, "Flood", "None"),
        )
        ev_str = ["|".join(sorted(set(lst))) if lst else "" for lst in ev_id_lists]

        df_c = pd.DataFrame(
            {
                "catchment_id": cid,
                "date": dates.dt.strftime("%Y-%m-%d"),
                "partition_status": partition_status,
                "y_flood": y_flood,
                "label_status": label_status,
                "flood_severity": severity,
                "event_ids": ev_str,
            }
        )
        all_records.append(df_c)

    if not all_records:
        return pd.DataFrame(
            columns=["catchment_id", "date", "partition_status", "y_flood", "label_status", "flood_severity", "event_ids"]
        )
    return pd.concat(all_records, ignore_index=True)


def summarize_label_counts(labels_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize positive, negative, and excluded counts per partition_status."""
    summary = (
        labels_df.groupby("partition_status")
        .agg(
            n_catchments=("catchment_id", "nunique"),
            total_days=("y_flood", "count"),
            flood_days=("y_flood", lambda s: int((s == 1).sum())),
            non_flood_days=("y_flood", lambda s: int((s == 0).sum())),
            excluded_days=("y_flood", lambda s: int((s == -1).sum())),
            excluded_buffer=("label_status", lambda s: int((s == "EXCLUDED_BOUNDARY_BUFFER").sum())),
            excluded_anomalous_duration=("label_status", lambda s: int((s == "EXCLUDED_ANOMALOUS_DURATION").sum())),
            excluded_outside_window=("label_status", lambda s: int((s == "EXCLUDED_OUTSIDE_INDOFLOODS_WINDOW").sum())),
            excluded_missing_obs=("label_status", lambda s: int((s == "EXCLUDED_MISSING_CAMELS_OBS").sum())),
        )
        .reset_index()
    )
    denom = summary["flood_days"] + summary["non_flood_days"]
    summary["flood_prevalence_pct"] = np.where(denom > 0, summary["flood_days"] / denom * 100.0, 0.0)
    return summary
