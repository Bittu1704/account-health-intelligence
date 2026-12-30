import numpy as np
import pandas as pd
import pytest

from ahsp import Config, Signal, default_config
from ahsp.scoring import composite, contributions, fit_reference, subscores


def cfg2():
    return Config(signals=[Signal("bad_share", 1.0, 0.5, False), Signal("nps", 1.0, -40, True)],
                  anomaly=default_config().anomaly.__class__(robust_signals=["bad_share"]),
                  escalation=default_config().escalation.__class__(warning_to_risky_signals=["bad_share"])).validate()


def test_anchors_and_clipping():
    cfg = cfg2()
    ref = {"bad_share": 0.1, "nps": 40}
    df = pd.DataFrame({"bad_share": [0.1, 0.3, 0.5, 0.9, 0.0], "nps": [40, 0, -40, -90, 70]})
    s = subscores(df, ref, cfg)
    assert list(s.s_bad_share) == [100, 50, 0, 0, 100]
    assert list(s.s_nps) == [100, 50, 0, 0, 100]


def test_weights_normalized_and_missing_renormalized():
    cfg = cfg2()
    sub = pd.DataFrame({"s_bad_share": [80.0, 80.0], "s_nps": [40.0, np.nan]})
    c = composite(sub, cfg)
    assert c.H.tolist() == pytest.approx([60.0, 80.0])
    assert c.confidence.tolist() == pytest.approx([1.0, 0.5])


def test_contributions_add_up():
    cfg = default_config()
    row = pd.Series({"s_" + k: v for k, v in zip(cfg.signal_names, [100, 90, 50, 70, 100, 20, 60, 100, 95, 80])})
    H = composite(row.to_frame().T.astype(float), cfg).H.iloc[0]
    lost = contributions(row, cfg).points_lost.sum()
    assert 100 - lost == pytest.approx(H)


def test_reference_is_median():
    cfg = cfg2()
    ref = fit_reference(pd.DataFrame({"bad_share": [0.1, 0.2, 0.3], "nps": [10, 20, 30]}), cfg)
    assert ref == {"bad_share": 0.2, "nps": 20}
