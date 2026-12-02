"""
Capstone Live Demonstration Script — Flood Predictor: ML-Based Flood Prediction for Ungauged Rivers.

Showcases end-to-end reproducible inference across:
1. Held-out unseen Narmada test gauges (comparing Option B quantiles + Strict t-1 classifier).
2. All 5 operational ungauged demonstration catchments (no ground-truth flood labels fabricated).
3. Explicit UNKNOWN / INSUFFICIENT DATA handling when lookback history (<64 days) is missing.

Usage:
    python -m experiments.demo.capstone_demo
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.predict import EndToEndFloodPredictor


def main() -> int:
    print("=" * 84)
    print("CAPSTONE LIVE DEMO — FLOOD PREDICTOR FOR UNGAUGED RIVERS (STRICT t-1 PIPELINE)")
    print("=" * 84)

    engine = EndToEndFloodPredictor(repo_root=REPO_ROOT)
    print("Loaded frozen checkpoints: RegionalTCN + RiverGAT + QuantileHead + Strict t-1 XGBoost\n")

    demo_cases = [
        ("12026", "2005-08-18", "Held-out Unseen Test (Narmada - Handia)"),
        ("12004", "2006-08-05", "Held-out Unseen Test (Narmada - Burhanpur/Barmanghat)"),
        ("05020", "2005-08-18", "Operational Ungauged Demo Catchment (05020)"),
        ("15029", "2005-08-18", "Operational Ungauged Demo Catchment (15029)"),
        ("17004", "2005-08-18", "Operational Ungauged Demo Catchment (17004)"),
        ("17010", "2005-08-18", "Operational Ungauged Demo Catchment (17010)"),
        ("17020", "2005-08-18", "Operational Ungauged Demo Catchment (17020)"),
        ("12026", "1980-01-05", "Edge Case: Insufficient <64d Lookback -> UNKNOWN"),
    ]

    rows = []
    for gid, dt, desc in demo_cases:
        res = engine.predict(gid, dt)
        rows.append(res)
        if res["status"] == "OK":
            print(
                f"[{res['partition']:13s}] {gid} @ {dt} | "
                f"Q10/Q50/Q90 = {res['q10_m3s']:7.1f} / {res['q50_m3s']:7.1f} / {res['q90_m3s']:7.1f} m3/s | "
                f"Risk={res['experimental_risk_score']:.4f} | "
                f"Flood={res['flood_prediction']:3s} | Tier={res['risk_category']:9s} | {desc}"
            )
        else:
            print(
                f"[{res['partition']:13s}] {gid} @ {dt} | "
                f"STATUS={res['status']} | Flood={res['flood_prediction']} | "
                f"Tier={res['risk_category']} | {res['status_reason']}"
            )

    print("\nDisclaimers:")
    print(" - Causal guarantee: zero same-day (t) observed weather is used in operational inference.")
    print(" - Categories NORMAL / ALERT (0.21) / HIGH_RISK (0.69) / UNKNOWN are experimental ML screening tiers, NOT official CWC levels.")
    print(" - Ungauged demo catchments have no observed discharge/INDOFLOODS labels; forward outputs only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
