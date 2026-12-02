"""
Track B: Supervised ML Flood Prediction Classifier (INDOFLOODS + Out-of-Sample Forecasts).

Maintains strict separation from Track A (src/flood_risk/):
- Track A uses retrospective statistical high-flow thresholds (Q98/Q95).
- Track B trains supervised binary flood classifiers (RandomForest, XGBoost) using
  real INDOFLOODS daily flood-event labels and out-of-sample discharge forecasts.
"""

from src.flood_classifier.dataset import (
    load_indofloods_tables,
    match_indofloods_to_camels,
    compare_indofloods_vs_camels_records,
)
from src.flood_classifier.label_generation import (
    build_daily_flood_labels,
    summarize_label_counts,
)

__all__ = [
    "load_indofloods_tables",
    "match_indofloods_to_camels",
    "compare_indofloods_vs_camels_records",
    "build_daily_flood_labels",
    "summarize_label_counts",
]
