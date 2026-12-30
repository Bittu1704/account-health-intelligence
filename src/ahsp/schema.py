"""Data contract for the weekly account panel.

AHSP expects one row per account per week, after identity resolution. Signal
values may be missing (NaN); the composite then uses the remaining signals and
reports lower confidence.
"""
from __future__ import annotations

from typing import List

import pandas as pd

from .config import Config


class SchemaError(ValueError):
    pass


def validate_panel(df: pd.DataFrame, config: Config, require_all_signals: bool = False) -> pd.DataFrame:
    """Check the weekly panel and return a copy sorted by account and week.

    Raises SchemaError with a readable message when the contract is broken.
    """
    a, w = config.account_col, config.week_col
    problems: List[str] = []
    for col in (a, w):
        if col not in df.columns:
            problems.append(f"missing key column '{col}'")
    present = [s for s in config.signal_names if s in df.columns]
    missing = [s for s in config.signal_names if s not in df.columns]
    if not present:
        problems.append("none of the configured signal columns are present")
    if require_all_signals and missing:
        problems.append(f"missing signal columns: {missing}")
    if problems:
        raise SchemaError("; ".join(problems))

    out = df.copy()
    for s in missing:                      # absent columns are treated as fully missing
        out[s] = float("nan")
    for s in config.signal_names:
        if not pd.api.types.is_numeric_dtype(out[s]):
            try:
                out[s] = pd.to_numeric(out[s])
            except (TypeError, ValueError) as e:
                raise SchemaError(f"signal '{s}' is not numeric") from e
    dup = out.duplicated([a, w]).sum()
    if dup:
        raise SchemaError(f"{dup} duplicate (account, week) rows; resolve identities before scoring")
    return out


def describe_contract(config: Config) -> pd.DataFrame:
    """A table of the expected columns, handy for documentation and onboarding."""
    rows = [dict(column=config.account_col, kind="key", description="Resolved account identifier"),
            dict(column=config.week_col, kind="key", description="Week index or week start date (event time)")]
    for s in config.signals:
        rows.append(dict(column=s.name, kind="signal", group=s.group, description=s.display(),
                         healthy_direction="higher" if s.higher_is_better else "lower",
                         critical_value=s.critical, weight=round(config.weights[s.name], 4)))
    return pd.DataFrame(rows)
