# The other tests for this file need modules that do not exist yet:
#   test_outputs_present_and_bounded, test_risky_only_via_escalation and
#   test_missing_signals_lower_confidence need the synthetic data generator.
#   test_latest_and_card needs the generator and the account cards.
import pandas as pd

from ahsp.config import default_config
from ahsp.escalation import escalate


def test_escalation_rules():
    cfg = default_config()
    df = pd.DataFrame({"account_id": [1] * 4, "week": range(4), "H": [50, 50, 20, 20],
                       "anomaly": [False, True, False, False],
                       "z_disc": [0, 0, 0, 0], "z_port": [0, 0, 0, 5]})
    assert escalate(df, cfg).tolist() == ["Bad", "Warning", "Risky", "Risky"]
