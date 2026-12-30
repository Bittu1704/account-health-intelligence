"""AHSP: Account Health Scoring Pipeline.

An explainable early-warning framework for B2B account health.
"""
from .config import Config, Signal, Levels, AnomalyConfig, EscalationConfig, default_config

__version__ = "0.1.0.dev0"
__all__ = ["Config", "Signal", "Levels", "AnomalyConfig", "EscalationConfig", "default_config", "__version__"]
