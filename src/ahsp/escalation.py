"""Health levels and escalation rules.

Base levels from the composite H:
    Excellent (H >= 80), Good (60 to 80), Bad (30 to 60), Warning (below 30).
Escalation adds urgency when anomaly evidence agrees with a weak score:
    * Bad with an anomaly flag becomes Warning.
    * Warning becomes Risky when a robust z-score on disconnects or port-outs fires,
      or when the account was already Warning the previous week.
Risky is only reachable through escalation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

LEVELS = ["Excellent", "Good", "Bad", "Warning", "Risky"]
SEVERITY = {lv: i for i, lv in enumerate(LEVELS)}


def base_level(H, config: Config) -> np.ndarray:
    lv = config.levels
    H = np.asarray(H, dtype=float)
    return np.select([H >= lv.excellent, H >= lv.good, H >= lv.bad], ["Excellent", "Good", "Bad"], "Warning")


def escalate(df: pd.DataFrame, config: Config) -> pd.Series:
    """Apply escalation. df must be sorted by account and week and hold H, anomaly and z_ columns."""
    esc = config.escalation
    level = pd.Series(base_level(df["H"], config), index=df.index)
    if esc.bad_with_anomaly_to_warning:
        level[df["anomaly"] & (level == "Bad")] = "Warning"
    triggers = pd.Series(False, index=df.index)
    zc = ["z_" + k for k in esc.warning_to_risky_signals if "z_" + k in df.columns]
    if zc:
        triggers |= (df[zc].abs() > config.anomaly.z_threshold).any(axis=1)
    if esc.warning_to_risky_consecutive:
        prev = level.groupby(df[config.account_col]).shift(1).eq("Warning")
        triggers |= prev
    level[(level == "Warning") & triggers] = "Risky"
    return level


def at_least(level: pd.Series, minimum: str) -> pd.Series:
    """True where the level is at least as severe as `minimum` (e.g. at_least(lv, 'Bad'))."""
    return level.map(SEVERITY) >= SEVERITY[minimum]
