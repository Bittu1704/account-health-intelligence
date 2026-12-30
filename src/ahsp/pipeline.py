"""HealthScorer: the end-to-end scoring pipeline.

    scorer = HealthScorer().fit(reference_weeks)
    scored = scorer.score(weekly_panel)

fit() learns the healthy reference for each signal and the isolation forest from a
reference period. score() returns the input rows with sub-scores, the composite H,
confidence, anomaly evidence, and the escalated level.
"""
from __future__ import annotations

from typing import Dict, Optional

import pandas as pd

from .anomaly import PortfolioForest, anomaly_flags, robust_z
from .config import Config, default_config
from .escalation import base_level, escalate
from .schema import validate_panel
from .scoring import composite, fit_reference, subscores


class HealthScorer:
    def __init__(self, config: Optional[Config] = None, random_state: int = 0):
        self.config = (config or default_config()).validate()
        self.random_state = random_state
        self.reference_: Optional[Dict[str, float]] = None
        self.forest_: Optional[PortfolioForest] = None

    # ---------------------------------------------------------------- fitting
    def fit(self, reference_panel: pd.DataFrame) -> "HealthScorer":
        """Learn the healthy reference and the isolation forest from a reference period.

        Row order is kept as given (the isolation forest's sampling depends on it).
        """
        ref = validate_panel(reference_panel, self.config)
        self.reference_ = fit_reference(ref, self.config)
        self.forest_ = PortfolioForest(self.config, random_state=self.random_state).fit(ref, fill=self.reference_)
        return self

    # ---------------------------------------------------------------- scoring
    def score(self, panel: pd.DataFrame) -> pd.DataFrame:
        """Score every account-week. Include enough history before the weeks of interest
        for the trailing robust z-score window (12 weeks by default)."""
        if self.reference_ is None:
            raise RuntimeError("call fit() before score()")
        cfg = self.config
        df = validate_panel(panel, cfg)
        sub = subscores(df, self.reference_, cfg)
        comp = composite(sub, cfg)
        df = pd.concat([df, sub, comp], axis=1)
        df["low_confidence"] = df["confidence"] < cfg.low_confidence_below
        df = df.sort_values([cfg.account_col, cfg.week_col])
        z_sigs = sorted(set(cfg.anomaly.robust_signals) | set(cfg.escalation.warning_to_risky_signals),
                        key=cfg.signal_names.index)
        df = pd.concat([df, robust_z(df, z_sigs, cfg)], axis=1)
        iso = self.forest_.score(df)
        df = pd.concat([df, anomaly_flags(df, iso, self.forest_.threshold, cfg)], axis=1)
        df["base_level"] = base_level(df["H"], cfg)
        df["level"] = escalate(df, cfg)
        return df

    def fit_score(self, panel: pd.DataFrame, reference_until: int) -> pd.DataFrame:
        """Convenience: fit on weeks before `reference_until`, then score the whole panel."""
        w = self.config.week_col
        return self.fit(panel[panel[w] < reference_until]).score(panel)

    def latest(self, scored: pd.DataFrame, active_only: bool = True) -> pd.DataFrame:
        """One row per account: its most recent week, ordered by severity then score.

        active_only: keep only accounts present in the latest week of the panel
        (accounts that already left drop out of the current watch list).
        """
        from .escalation import SEVERITY
        a, w = self.config.account_col, self.config.week_col
        last = scored.sort_values(w).groupby(a).tail(1).copy()
        if active_only:
            last = last[last[w] == scored[w].max()]
        last["severity"] = last["level"].map(SEVERITY)
        return last.sort_values(["severity", "H"], ascending=[False, True]).drop(columns="severity")
