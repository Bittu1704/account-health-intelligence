"""Account cards: why an account has its level, in terms a sales team can act on."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from .config import Config, default_config
from .scoring import contributions

ACTIONS = {
    "Excellent": "No action. Consider for expansion or advocacy.",
    "Good": "Monitor. Review drivers at the next regular touchpoint.",
    "Bad": "Contact the account owner this month and address the top drivers.",
    "Warning": "Escalate to the account owner this week with a remediation plan.",
    "Risky": "Immediate executive outreach; disconnect or port-out activity detected.",
}


@dataclass
class AccountCard:
    account_id: object
    week: object
    level: str
    score: float
    confidence: float
    score_change: Optional[float]
    drivers: pd.DataFrame
    anomaly: bool
    anomaly_signals: List[str] = field(default_factory=list)
    themes: List[str] = field(default_factory=list)
    action: str = ""

    def to_text(self, top: int = 3) -> str:
        lines = [f"Account {self.account_id}  |  week {self.week}",
                 f"Level: {self.level}   Score: {self.score:.1f}/100" +
                 (f"   Change over 4 weeks: {self.score_change:+.1f}" if self.score_change is not None else ""),
                 f"Data confidence: {self.confidence:.0%}" + ("  (low: review data quality)" if self.confidence < 0.7 else "")]
        d = self.drivers.dropna(subset=["points_lost"])
        d = d[d.points_lost > 0.5].head(top)
        if len(d):
            lines.append("Main drivers:")
            for _, r in d.iterrows():
                lines.append(f"  - {r.label}: sub-score {r.subscore:.0f}, costs {r.points_lost:.1f} points")
        if self.anomaly:
            lines.append("Anomaly: sudden change in " + (", ".join(self.anomaly_signals) or "signal pattern"))
        if self.themes:
            lines.append("Customer themes: " + ", ".join(self.themes))
        lines.append("Suggested action: " + self.action)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["drivers"] = self.drivers.to_dict("records")
        return d


def account_card(scored: pd.DataFrame, account_id, config: Optional[Config] = None, week=None,
                 themes: Optional[List[str]] = None, lookback: int = 4) -> AccountCard:
    """Build the card for one account at `week` (default: its latest scored week)."""
    cfg = config or default_config()
    a, w = cfg.account_col, cfg.week_col
    hist = scored[scored[a] == account_id].sort_values(w)
    if hist.empty:
        raise KeyError(f"account {account_id} not found")
    row = hist.iloc[-1] if week is None else hist[hist[w] == week].iloc[0]
    past = hist[hist[w] <= row[w]]
    change = float(row.H - past.iloc[-1 - lookback].H) if len(past) > lookback else None
    zcols = [c for c in hist.columns if c.startswith("z_")]
    fired = [cfg.signal(c[2:]).display() for c in zcols
             if pd.notna(row[c]) and abs(row[c]) > cfg.anomaly.z_threshold]
    return AccountCard(account_id=account_id, week=row[w], level=row.level, score=float(row.H),
                       confidence=float(row.confidence), score_change=change,
                       drivers=contributions(row, cfg), anomaly=bool(row.anomaly),
                       anomaly_signals=fired if row.anomaly else [], themes=themes or [],
                       action=ACTIONS.get(row.level, ""))


def watch_list(latest: pd.DataFrame, accounts: Optional[pd.DataFrame] = None, config: Optional[Config] = None,
               minimum: str = "Bad", revenue_col: str = "mrc") -> pd.DataFrame:
    """Accounts at `minimum` level or worse, most urgent first: by level, then revenue, then score.

    Adding revenue puts the most valuable at-risk accounts at the top of each level.
    """
    from .escalation import SEVERITY
    cfg = config or default_config()
    df = latest[latest["level"].map(SEVERITY) >= SEVERITY[minimum]].copy()
    if accounts is not None and revenue_col in accounts.columns:
        df = df.merge(accounts[[cfg.account_col, revenue_col]], on=cfg.account_col, how="left")
    else:
        df[revenue_col] = np.nan
    df["severity"] = df["level"].map(SEVERITY)
    df = df.sort_values(["severity", revenue_col, "H"], ascending=[False, False, True], na_position="last")
    df["priority"] = np.arange(1, len(df) + 1)
    cols = ["priority", cfg.account_col, "level", "H", "confidence", "anomaly", revenue_col]
    return df[cols].reset_index(drop=True)


def portfolio_summary(latest: pd.DataFrame, accounts: Optional[pd.DataFrame] = None,
                      config: Optional[Config] = None, revenue_col: str = "mrc") -> pd.DataFrame:
    """Accounts and (optionally) revenue per level for the latest week."""
    from .escalation import LEVELS
    cfg = config or default_config()
    df = latest
    if accounts is not None and revenue_col in accounts.columns:
        df = df.merge(accounts[[cfg.account_col, revenue_col]], on=cfg.account_col, how="left")
    agg = {"accounts": (cfg.account_col, "count")}
    if revenue_col in df.columns:
        agg["revenue"] = (revenue_col, "sum")
    out = df.groupby("level").agg(**agg).reindex(LEVELS).fillna(0)
    out["share_of_accounts"] = out["accounts"] / max(out["accounts"].sum(), 1)
    if "revenue" in out:
        out["share_of_revenue"] = out["revenue"] / max(out["revenue"].sum(), 1)
    return out
