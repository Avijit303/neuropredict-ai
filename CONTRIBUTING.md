# Contributing to NeuroPredict AI

Thank you for your interest in improving NeuroPredict AI.

## Contribution guidelines

1. Open an issue to describe a bug, research question, or proposed feature.
2. Keep changes focused and explain the reasoning behind them.
3. Add or update tests for changed behaviour.
4. Document data assumptions, metrics, and limitations.
5. Do not commit private datasets, credentials, API keys, or generated model files.

## Development setup

```bash
python -m venv .venv
# Activate the environment for your operating system.
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Research contributions

For model or evaluation changes, please document:
- the research question,
- the dataset and split strategy,
- the random seed,
- the evaluation metrics,
- any leakage risks,
- and known limitations.

Please avoid presenting synthetic-data results as real-world validation.
