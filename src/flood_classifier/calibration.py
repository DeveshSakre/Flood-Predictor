"""
Probability calibration, validation threshold tuning, bootstrap uncertainty,
and event-level evaluation for the Track B Supervised Flood Classifier.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


class ProbabilityCalibrator:
    """
    Post-hoc probability calibrator fitted strictly on out-of-sample validation data.
    Supports 'raw', 'platt' (sigmoid logistic scaling), and 'isotonic'.
    """

    def __init__(self, method: str = "platt"):
        self.method = method.lower().strip()
        if self.method not in ("raw", "platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method}")
        self._platt: Optional[LogisticRegression] = None
        self._iso: Optional[IsotonicRegression] = None

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray) -> "ProbabilityCalibrator":
        p = np.asarray(probs_val, dtype=np.float64).ravel()
        y = np.asarray(y_val, dtype=int).ravel()
        if self.method == "platt":
            self._platt = LogisticRegression(C=1.0, solver="lbfgs")
            self._platt.fit(self._to_logit(p), y)
        elif self.method == "isotonic":
            self._iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self._iso.fit(p, y)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
        if self.method == "raw":
            return p
        if self.method == "platt":
            assert self._platt is not None
            return np.clip(self._platt.predict_proba(self._to_logit(p))[:, 1], 0.0, 1.0)
        assert self._iso is not None
        return np.clip(self._iso.predict(p), 0.0, 1.0)


def apply_prior_shift(
    probs: np.ndarray,
    source_prior: float,
    target_prior: float,
    eps: float = 1e-7,
) -> np.ndarray:
    """
    Bayes prior-odds recalibration (Saerens et al.) adjusting calibrated probabilities
    from source prevalence `source_prior` to target climatological prevalence `target_prior`.
    """
    if not (0.0 < source_prior < 1.0) or not (0.0 < target_prior < 1.0):
        raise ValueError(f"Priors must lie strictly in (0, 1); got source={source_prior}, target={target_prior}")
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), eps, 1.0 - eps)
    odds_src = source_prior / (1.0 - source_prior)
    odds_tgt = target_prior / (1.0 - target_prior)
    log_shift = np.log(odds_tgt / odds_src)
    logit_p = np.log(p / (1.0 - p))
    p_adj = 1.0 / (1.0 + np.exp(-(logit_p + log_shift)))
    return np.clip(p_adj, 0.0, 1.0)


def classify_experimental_flood_tiers(
    probs: np.ndarray,
    alert_threshold: float,
    high_risk_threshold: float,
) -> np.ndarray:
    """
    Assign experimental ML classifier two-tier categories:
        - p < alert_threshold:                  'NORMAL'
        - alert_threshold <= p < high_risk:     'ALERT'
        - p >= high_risk_threshold:             'HIGH_RISK'

    Note: Experimental ML screening tiers only, NOT official CWC warning thresholds.
    """
    if not (0.0 <= alert_threshold < high_risk_threshold <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0 <= alert_threshold < high_risk_threshold <= 1; "
            f"got alert={alert_threshold}, high_risk={high_risk_threshold}"
        )
    p = np.asarray(probs, dtype=np.float64).ravel()
    return np.where(
        p >= high_risk_threshold,
        "HIGH_RISK",
        np.where(p >= alert_threshold, "ALERT", "NORMAL"),
    )


def select_best_calibrator(
    probs_val: np.ndarray,
    y_val: np.ndarray,
) -> Tuple[ProbabilityCalibrator, Dict[str, Dict[str, float]]]:
    """Compare raw, Platt, and Isotonic calibrators on validation Brier score & log loss."""
    diagnostics: Dict[str, Dict[str, float]] = {}
    best_cal: Optional[ProbabilityCalibrator] = None
    best_brier = float("inf")

    for method in ["raw", "platt", "isotonic"]:
        cal = ProbabilityCalibrator(method=method).fit(probs_val, y_val)
        p_cal = cal.transform(probs_val)
        brier = float(brier_score_loss(y_val, p_cal))
        ll = float(log_loss(y_val, np.clip(p_cal, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
        diagnostics[method] = {"brier_score": brier, "log_loss": ll}
        if brier < best_brier:
            best_brier = brier
            best_cal = cal

    assert best_cal is not None
    return best_cal, diagnostics


def optimize_probability_threshold(
    y_val: np.ndarray,
    probs_val: np.ndarray,
    beta: float = 1.5,
    min_thresh: float = 0.05,
    max_thresh: float = 0.95,
    step: float = 0.01,
) -> Dict[str, float]:
    """
    Tune the binary flood classification probability threshold on validation data
    (maximizing F-beta score, with beta=1.5 prioritizing flood recall while balancing precision).
    """
    y = np.asarray(y_val, dtype=int).ravel()
    p = np.asarray(probs_val, dtype=np.float64).ravel()

    best_t = 0.50
    best_score = -1.0
    best_f1 = 0.0
    for t in np.arange(min_thresh, max_thresh + 1e-9, step):
        preds = (p >= t).astype(int)
        score = float(fbeta_score(y, preds, beta=beta, zero_division=0))
        if score > best_score:
            best_score = score
            best_t = float(round(t, 4))
            best_f1 = float(f1_score(y, preds, zero_division=0))

    return {
        "best_threshold": best_t,
        "val_fbeta": best_score,
        "val_f1": best_f1,
        "beta": beta,
    }


def evaluate_binary_flood_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute full binary classification, probabilistic calibration, confusion matrix,
    and bootstrap 95% confidence intervals (vital for small test-sample periods).
    """
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(probs, dtype=np.float64).ravel(), 0.0, 1.0)
    y_pred = (p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    has_both = len(np.unique(y)) > 1

    pr_auc = float(average_precision_score(y, p)) if has_both else float("nan")
    roc_auc = float(roc_auc_score(y, p)) if has_both else float("nan")
    brier = float(brier_score_loss(y, p))
    ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))

    # Bootstrap 95% CI on recall, precision, F1, PR-AUC
    rng = np.random.default_rng(seed)
    boot_rec, boot_prec, boot_f1, boot_prauc = [], [], [], []
    n = len(y)
    if n > 0 and has_both:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            yb, pb = y[idx], p[idx]
            if yb.sum() == 0 or (yb == 0).sum() == 0:
                continue
            ypb = (pb >= threshold).astype(int)
            boot_rec.append(recall_score(yb, ypb, zero_division=0))
            boot_prec.append(precision_score(yb, ypb, zero_division=0))
            boot_f1.append(f1_score(yb, ypb, zero_division=0))
            boot_prauc.append(average_precision_score(yb, pb))

    def _ci(arr: List[float]) -> List[float]:
        if len(arr) < 10:
            return [float("nan"), float("nan")]
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    prob_true, prob_pred = calibration_curve(y, p, n_bins=10, strategy="quantile") if has_both else (np.array([]), np.array([]))

    return {
        "n_samples": int(n),
        "n_positive_flood_days": int(y.sum()),
        "n_negative_non_flood_days": int((y == 0).sum()),
        "positive_rate_pct": float(y.mean() * 100.0) if n > 0 else 0.0,
        "decision_threshold": float(threshold),
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y, y_pred, labels=[0, 1], average="macro", zero_division=0)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "log_loss": ll,
        "false_alarm_rate": far,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "bootstrap_95_ci": {
            "recall": _ci(boot_rec),
            "precision": _ci(boot_prec),
            "f1": _ci(boot_f1),
            "pr_auc": _ci(boot_prauc),
        },
        "calibration_curve": {
            "fraction_of_positives": prob_true.tolist(),
            "mean_predicted_value": prob_pred.tolist(),
        },
    }


def evaluate_event_level_detection(
    df_eval: pd.DataFrame,
    prob_col: str = "flood_probability",
    pred_col: str = "flood_binary_pred",
    date_col: str = "date",
    id_col: str = "catchment_id",
    tolerance_days: int = 1,
) -> Dict[str, Any]:
    """
    Evaluate detection at the discrete flood-event level (grouping contiguous
    y_flood == 1 days per catchment into events, checking whether at least one
    flood alarm occurred within +/- `tolerance_days` of the event window).
    """
    work = df_eval[[id_col, date_col, "y_flood", prob_col, pred_col]].copy()
    work["date_dt"] = pd.to_datetime(work[date_col])
    work = work.sort_values([id_col, "date_dt"]).reset_index(drop=True)

    events_total = 0
    events_detected = 0
    event_records = []

    for cid, grp in work.groupby(id_col):
        pos = grp[grp["y_flood"] == 1].copy()
        if pos.empty:
            continue
        gap = pos["date_dt"].diff().dt.days.fillna(999) > 1
        pos["ev_group"] = gap.cumsum()

        dates_arr = grp["date_dt"].to_numpy(dtype="datetime64[ns]")
        preds_arr = grp[pred_col].to_numpy()
        probs_arr = grp[prob_col].to_numpy(dtype=np.float64)

        for _, ev in pos.groupby("ev_group"):
            events_total += 1
            ev_min = ev["date_dt"].min()
            ev_max = ev["date_dt"].max()
            s_dt = np.datetime64(ev_min - pd.Timedelta(days=tolerance_days), "ns")
            e_dt = np.datetime64(ev_max + pd.Timedelta(days=tolerance_days), "ns")
            i0 = int(np.searchsorted(dates_arr, s_dt, side="left"))
            i1 = int(np.searchsorted(dates_arr, e_dt, side="right"))
            win_preds = preds_arr[i0:i1]
            win_probs = probs_arr[i0:i1]
            detected = bool(np.any(win_preds == 1))
            if detected:
                events_detected += 1
            event_records.append(
                {
                    "catchment_id": cid,
                    "event_start": ev_min.strftime("%Y-%m-%d"),
                    "event_end": ev_max.strftime("%Y-%m-%d"),
                    "duration_days": int(len(ev)),
                    "max_pred_prob": float(win_probs.max()) if len(win_probs) > 0 else float("nan"),
                    "detected": detected,
                }
            )

    return {
        "tolerance_days": int(tolerance_days),
        "events_total": int(events_total),
        "events_detected": int(events_detected),
        "events_missed": int(events_total - events_detected),
        "event_detection_rate": float(events_detected / events_total) if events_total > 0 else float("nan"),
        "events": event_records,
    }
