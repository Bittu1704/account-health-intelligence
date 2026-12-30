"""Sub-scores and the composite health score.

Each signal is mapped to a 0 to 100 sub-score anchored to two points:
  * the healthy reference (the median over a reference period) scores 100,
  * the configured critical value scores 0,
with linear interpolation in between and clipping outside. The composite H is the
weighted mean of the available sub-scores; when signals are missing the weights
are renormalized and the available share of weight is reported as confidence.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .config import Config


def fit_reference(train: pd.DataFrame, config: Config) -> Dict[str, float]:
    """Healthy reference value per signal: the median over the reference period."""
    ref = {}
    for s in config.signals:
        v = train[s.name].median()
        if pd.isna(v):
            raise ValueError(f"signal '{s.name}' has no values in the reference period")
        if np.isclose(v, s.critical):
            raise ValueError(f"reference and critical value coincide for '{s.name}'")
        ref[s.name] = float(v)
    return ref


def subscores(df: pd.DataFrame, reference: Dict[str, float], config: Config) -> pd.DataFrame:
    """Return a frame of sub-scores s_<signal> in [0, 100] (NaN where the signal is missing)."""
    out = pd.DataFrame(index=df.index)
    for s in config.signals:
        r, c = reference[s.name], s.critical
        z = ((df[s.name] - r) / (c - r)).clip(0, 1)
        out["s_" + s.name] = 100 * (1 - z)
    return out


def composite(sub: pd.DataFrame, config: Config, keep: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """Weighted mean of available sub-scores, plus the confidence (available weight share).

    keep: optional subset of signal names (used for ablations); weights are renormalized.
    """
    names = list(keep) if keep is not None else config.signal_names
    w = config.weights
    total = sum(w[k] for k in names)
    S = sub[["s_" + k for k in names]].to_numpy(dtype=float)
    W = np.array([w[k] / total for k in names])
    avail = ~np.isnan(S)
    den = (avail * W).sum(axis=1)
    num = np.where(avail, S, 0.0) @ W
    with np.errstate(invalid="ignore", divide="ignore"):
        H = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    H = np.clip(H, 0.0, 100.0)  # guard against floating point overshoot
    return pd.DataFrame({"H": H, "confidence": den}, index=sub.index)


def contributions(sub_row: pd.Series, config: Config) -> pd.DataFrame:
    """Points lost per signal relative to a perfect score, for one account-week.

    The composite equals 100 minus the sum of the points lost (when all signals are present).
    """
    rows = []
    for s in config.signals:
        v = sub_row.get("s_" + s.name, np.nan)
        rows.append(dict(signal=s.name, label=s.display(), group=s.group, weight=config.weights[s.name],
                         subscore=v, points_lost=np.nan if pd.isna(v) else config.weights[s.name] * (100 - v)))
    return pd.DataFrame(rows).sort_values("points_lost", ascending=False, na_position="last").reset_index(drop=True)
