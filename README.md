# Account Health Intelligence

The Python package is `ahsp` (Account Health Scoring Pipeline).

An open-source, explainable early-warning framework for B2B account health: weighted sub-scores
anchored to a healthy reference, a five-level status, anomaly-based escalation, and an evaluation
harness that measures precision, recall and lead time.

Work in progress. This first version contains the configuration (signals, weights, critical values,
levels) and the input data contract.

```bash
git clone https://github.com/Bittu1704/account-health-intelligence.git
cd account-health-intelligence
pip install -e ".[dev]"
pytest
```

License: MIT
