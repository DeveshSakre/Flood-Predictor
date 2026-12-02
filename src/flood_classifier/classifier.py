"""
Supervised Binary Flood Classifiers (Random Forest baseline & XGBoost Classifier).

Trained strictly on out-of-sample discharge forecasts + causal weather/static
features against verified INDOFLOODS daily labels (0 = NO FLOOD, 1 = FLOOD).
Handles heavy class imbalance via class_weight / scale_pos_weight and fits all
imputers strictly on training folds.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb

from src.flood_classifier.feature_builder import assert_no_target_leakage


class SupervisedFloodClassifier:
    """Wrapper for Random Forest or XGBoost binary flood classification."""

    def __init__(
        self,
        model_type: str = "xgboost",
        feature_cols: Optional[Sequence[str]] = None,
        params: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
    ):
        self.model_type = model_type.lower().strip()
        if self.model_type not in ("random_forest", "xgboost"):
            raise ValueError(f"model_type must be 'random_forest' or 'xgboost', got '{model_type}'")
        self.feature_cols: List[str] = list(feature_cols) if feature_cols is not None else []
        self.params: Dict[str, Any] = dict(params or {})
        self.random_state = int(random_state)
        self.pipeline: Optional[Pipeline] = None
        self.scale_pos_weight_: float = 1.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: Union[pd.Series, np.ndarray],
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[Union[pd.Series, np.ndarray]] = None,
    ) -> "SupervisedFloodClassifier":
        if not self.feature_cols:
            self.feature_cols = list(X_train.columns)
        assert_no_target_leakage(self.feature_cols)

        X_tr = X_train[self.feature_cols].to_numpy(dtype=np.float32)
        y_tr = np.asarray(y_train, dtype=int).ravel()

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"Training labels must contain both classes; got pos={n_pos}, neg={n_neg}.")

        self.scale_pos_weight_ = float(n_neg / max(n_pos, 1))
        imputer = SimpleImputer(strategy="median")

        if self.model_type == "random_forest":
            rf_cfg = {
                "n_estimators": 300,
                "max_depth": 14,
                "min_samples_leaf": 5,
                "class_weight": "balanced_subsample",
                "random_state": self.random_state,
                "n_jobs": -1,
            }
            rf_cfg.update(self.params)
            clf = RandomForestClassifier(**rf_cfg)
            self.pipeline = Pipeline([("imputer", imputer), ("clf", clf)])
            self.pipeline.fit(X_tr, y_tr)
        else:
            xgb_cfg = {
                "n_estimators": 400,
                "learning_rate": 0.05,
                "max_depth": 5,
                "min_child_weight": 5,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_alpha": 1.0,
                "reg_lambda": 5.0,
                "scale_pos_weight": min(self.scale_pos_weight_, 50.0),
                "eval_metric": "aucpr",
                "tree_method": "hist",
                "random_state": self.random_state,
                "n_jobs": -1,
            }
            xgb_cfg.update(self.params)

            X_tr_imp = imputer.fit_transform(X_tr)
            if X_val is not None and y_val is not None:
                X_v = imputer.transform(X_val[self.feature_cols].to_numpy(dtype=np.float32))
                y_v = np.asarray(y_val, dtype=int).ravel()
                xgb_cfg.setdefault("early_stopping_rounds", 40)
                clf = xgb.XGBClassifier(**xgb_cfg)
                clf.fit(X_tr_imp, y_tr, eval_set=[(X_v, y_v)], verbose=False)
            else:
                clf = xgb.XGBClassifier(**xgb_cfg)
                clf.fit(X_tr_imp, y_tr, verbose=False)
            self.pipeline = Pipeline([("imputer", imputer), ("clf", clf)])

        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Classifier is not fitted yet.")
        X_mat = X[self.feature_cols].to_numpy(dtype=np.float32)
        probs = self.pipeline.predict_proba(X_mat)[:, 1]
        return np.clip(probs.astype(np.float64), 0.0, 1.0)

    def get_feature_importances(self) -> pd.Series:
        if self.pipeline is None:
            raise RuntimeError("Classifier is not fitted yet.")
        clf = self.pipeline.named_steps["clf"]
        imps = clf.feature_importances_
        return pd.Series(imps, index=self.feature_cols).sort_values(ascending=False)

    def save(self, filepath: Union[str, Path]) -> Path:
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model_type": self.model_type,
                "feature_cols": self.feature_cols,
                "params": self.params,
                "random_state": self.random_state,
                "scale_pos_weight": self.scale_pos_weight_,
                "pipeline": self.pipeline,
            },
            p,
        )
        return p

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "SupervisedFloodClassifier":
        obj = joblib.load(filepath)
        inst = cls(
            model_type=obj["model_type"],
            feature_cols=obj["feature_cols"],
            params=obj["params"],
            random_state=obj["random_state"],
        )
        inst.scale_pos_weight_ = float(obj.get("scale_pos_weight", 1.0))
        inst.pipeline = obj["pipeline"]
        return inst
