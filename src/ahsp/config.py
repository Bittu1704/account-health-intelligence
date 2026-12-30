"""Configuration for the Account Health Scoring Pipeline.

Everything a team is likely to tune lives here: which signals exist, which direction
is healthy, how much each one weighs, where the critical value sits, the level
thresholds, and the anomaly and escalation settings. The defaults reproduce the
configuration evaluated in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional

import yaml


@dataclass
class Signal:
    """One weekly account signal.

    name: column name in the weekly panel.
    weight: share of the composite score (weights are renormalized to sum to one).
    critical: value at which the sub-score reaches 0.
    higher_is_better: True for signals such as NPS, where a drop is bad.
    group: signal group, used for reporting and for the weight chart.
    label: human readable name for account cards.
    """
    name: str
    weight: float
    critical: float
    higher_is_better: bool = False
    group: str = "other"
    label: Optional[str] = None

    def display(self) -> str:
        return self.label or self.name


@dataclass
class Levels:
    """Lower bounds of each health level on the 0 to 100 score."""
    excellent: float = 80.0
    good: float = 60.0
    bad: float = 30.0          # below this the account is Warning


@dataclass
class AnomalyConfig:
    """Two detectors that must agree before an account is flagged."""
    robust_signals: List[str] = field(default_factory=lambda: ["disc", "port", "zero", "susp"])
    window: int = 12           # trailing weeks for the robust z-score
    min_periods: int = 8
    z_threshold: float = 3.0
    iforest_estimators: int = 200
    iforest_quantile: float = 0.95
    require_both: bool = True


@dataclass
class EscalationConfig:
    """Rules that move an account to a more urgent level."""
    bad_with_anomaly_to_warning: bool = True
    warning_to_risky_signals: List[str] = field(default_factory=lambda: ["disc", "port"])
    warning_to_risky_consecutive: bool = True


@dataclass
class Config:
    signals: List[Signal]
    levels: Levels = field(default_factory=Levels)
    anomaly: AnomalyConfig = field(default_factory=AnomalyConfig)
    escalation: EscalationConfig = field(default_factory=EscalationConfig)
    low_confidence_below: float = 0.7   # share of total weight that must be available
    account_col: str = "account_id"
    week_col: str = "week"

    # ------------------------------------------------------------------ helpers
    @property
    def signal_names(self) -> List[str]:
        return [s.name for s in self.signals]

    @property
    def weights(self) -> Dict[str, float]:
        total = sum(s.weight for s in self.signals)
        return {s.name: s.weight / total for s in self.signals}

    def signal(self, name: str) -> Signal:
        for s in self.signals:
            if s.name == name:
                return s
        raise KeyError(name)

    def group_weights(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for s in self.signals:
            out[s.group] = out.get(s.group, 0.0) + self.weights[s.name]
        return out

    def validate(self) -> "Config":
        names = self.signal_names
        if len(names) != len(set(names)):
            raise ValueError("signal names must be unique")
        if any(s.weight < 0 for s in self.signals):
            raise ValueError("weights must be non-negative")
        if sum(s.weight for s in self.signals) <= 0:
            raise ValueError("at least one signal needs a positive weight")
        lv = self.levels
        if not (100 >= lv.excellent > lv.good > lv.bad >= 0):
            raise ValueError("levels must satisfy 100 >= excellent > good > bad >= 0")
        for k in self.anomaly.robust_signals + self.escalation.warning_to_risky_signals:
            if k not in names:
                raise ValueError(f"anomaly/escalation signal '{k}' is not a configured signal")
        return self

    # ---------------------------------------------------------------------- I/O
    def to_dict(self) -> dict:
        return asdict(self)

    def to_yaml(self, path: str | Path) -> None:
        def plain(x):
            if isinstance(x, dict):
                return {k: plain(v) for k, v in x.items()}
            if isinstance(x, list):
                return [plain(v) for v in x]
            return x.item() if hasattr(x, "item") else x
        Path(path).write_text(yaml.safe_dump(plain(self.to_dict()), sort_keys=False))

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls(
            signals=[Signal(**s) for s in d["signals"]],
            levels=Levels(**d.get("levels", {})),
            anomaly=AnomalyConfig(**d.get("anomaly", {})),
            escalation=EscalationConfig(**d.get("escalation", {})),
            low_confidence_below=d.get("low_confidence_below", 0.7),
            account_col=d.get("account_col", "account_id"),
            week_col=d.get("week_col", "week"),
        ).validate()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        return cls.from_dict(yaml.safe_load(Path(path).read_text()))


def default_config() -> Config:
    """The ten-signal B2B telecom configuration evaluated in the paper."""
    S = Signal
    return Config(signals=[
        S("yoy", 0.15, -0.25, True, "Revenue and size", "Year-over-year revenue growth"),
        S("act", 0.05, 0.0, True, "Revenue and size", "New line activations (share)"),
        S("zero", 0.15, 0.50, False, "Early churn indicators", "Zero-usage lines (share)"),
        S("susp", 0.10, 0.10, False, "Early churn indicators", "Suspended lines (share)"),
        S("port", 0.08, 0.05, False, "Early churn indicators", "Port-out requests (share)"),
        S("disc", 0.07, 0.06, False, "Early churn indicators", "Disconnects (share)"),
        S("late", 0.10, 0.60, False, "Financial behavior", "Late payments (share)"),
        S("calls", 0.10, 12.0, False, "Customer and network experience", "Care and trouble calls"),
        S("nps", 0.10, -40.0, True, "Customer and network experience", "Net promoter score"),
        S("netexp", 0.10, 45.0, True, "Customer and network experience", "Network experience score"),
    ]).validate()
