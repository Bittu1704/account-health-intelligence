"""AHSP: Account Health Scoring Pipeline.

An explainable early-warning framework for B2B account health.
"""
from .config import Config, Signal, Levels, AnomalyConfig, EscalationConfig, default_config
from .pipeline import HealthScorer
from .escalation import LEVELS
from .explain import account_card, watch_list

__version__ = "0.1.0.dev0"
__all__ = ["Config", "Signal", "Levels", "AnomalyConfig", "EscalationConfig", "default_config",
           "HealthScorer", "LEVELS", "account_card", "watch_list", "__version__"]
