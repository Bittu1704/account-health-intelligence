"""Anomaly detection: a per-account robust z-score and a portfolio isolation forest.

The robust z-score compares each week with the same account's trailing window using
the median and the median absolute deviation (MAD scaled by 1.4826), so it reacts to
sudden change in an account's own history. The isolation forest scores how unusual
the combination of signals is across the portfolio. By default an account-week is
flagged only when both agree, which suppresses flags caused by one noisy signal.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import Config

MAD_SCALE = 1.4826

# feature order used by the isolation forest in the paper; kept so results reproduce exactly
PAPER_IFOREST_ORDER = ["zero", "susp", "port", "disc", "late", "calls", "nps", "netexp", "yoy", "act"]


def _mad(v: np.ndarray) -> float:
    return np.median(np.abs(v - np.median(v)))


def robust_z(df: pd.DataFrame, signals: List[str], config: Config) -> pd.DataFrame:
    """Robust z-score of each signal against the account's own trailing window.

    df must be sorted by account and week. Returns z_<signal> columns aligned to df.
    """
    a, cfg = config.account_col, config.anomaly
    out = pd.DataFrame(index=df.index)
    for k in signals:
        g = df.groupby(a)[k]
        med = g.transform(lambda s: s.shift(1).rolling(cfg.window, min_periods=cfg.min_periods).median())
        mad = g.transform(lambda s: s.shift(1).rolling(cfg.window, min_periods=cfg.min_periods).apply(_mad, raw=True))
        out["z_" + k] = (df[k] - med) / (MAD_SCALE * mad.replace(0, np.nan))
    return out


class PortfolioForest:
    """Isolation forest fitted on the reference period."""

    def __init__(self, config: Config, features: Optional[List[str]] = None, random_state: int = 0):
        self.config = config
        names = config.signal_names
        default = [k for k in PAPER_IFOREST_ORDER if k in names] + [k for k in names if k not in PAPER_IFOREST_ORDER]
        self.features = features or default
        self.random_state = random_state
        self.model: Optional[IsolationForest] = None
        self.threshold: Optional[float] = None
        self.fill: Dict[str, float] = {}

    def fit(self, train: pd.DataFrame, fill: Dict[str, float]) -> "PortfolioForest":
        self.fill = fill
        X = train[self.features].fillna(fill)
        cfg = self.config.anomaly
        self.model = IsolationForest(n_estimators=cfg.iforest_estimators, random_state=self.random_state).fit(X)
        self.threshold = float(np.quantile(-self.model.score_samples(X), cfg.iforest_quantile))
        return self

    def score(self, df: pd.DataFrame) -> pd.Series:
        if self.model is None:
            raise RuntimeError("fit the forest first")
        return pd.Series(-self.model.score_samples(df[self.features].fillna(self.fill)), index=df.index)


def anomaly_flags(z: pd.DataFrame, iso_score: pd.Series, threshold: float, config: Config) -> pd.DataFrame:
    """Combine both detectors into the final anomaly flag."""
    cfg = config.anomaly
    zc = ["z_" + k for k in cfg.robust_signals]
    robust = (z[zc].abs() > cfg.z_threshold).any(axis=1)
    iso = iso_score > threshold
    anom = (robust & iso) if cfg.require_both else (robust | iso)
    return pd.DataFrame({"robust_flag": robust, "iso_score": iso_score, "iso_flag": iso, "anomaly": anom})
