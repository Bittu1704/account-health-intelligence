import pandas as pd
import pytest

from ahsp import Config, default_config
from ahsp.schema import SchemaError, describe_contract, validate_panel


def test_yaml_roundtrip(tmp_path):
    cfg = default_config()
    cfg.to_yaml(tmp_path / "c.yaml")
    again = Config.from_yaml(tmp_path / "c.yaml")
    assert again.to_dict() == cfg.to_dict()
    assert sum(cfg.weights.values()) == pytest.approx(1.0)


def test_group_weights_match_paper():
    g = default_config().group_weights()
    assert g["Early churn indicators"] == pytest.approx(0.40)
    assert g["Customer and network experience"] == pytest.approx(0.30)
    assert g["Revenue and size"] == pytest.approx(0.20)
    assert g["Financial behavior"] == pytest.approx(0.10)


def test_bad_levels_rejected():
    d = default_config().to_dict(); d["levels"] = {"excellent": 50, "good": 60, "bad": 30}
    with pytest.raises(ValueError):
        Config.from_dict(d)


def test_schema_errors_and_missing_columns():
    cfg = default_config()
    with pytest.raises(SchemaError):
        validate_panel(pd.DataFrame({"week": [1]}), cfg)
    df = pd.DataFrame({"account_id": [1, 1], "week": [1, 1], "zero": [0.1, 0.2]})
    with pytest.raises(SchemaError):
        validate_panel(df, cfg)
    ok = validate_panel(df.iloc[:1], cfg)
    assert ok["nps"].isna().all()
    assert len(describe_contract(cfg)) == 12
