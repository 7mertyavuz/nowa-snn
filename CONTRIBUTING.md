# Contributing to `nowa-snn`

Contributions to the NumPy SNN core, methodology benchmarks, and reproducibility test gates are welcome!

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

## Verification Gates

Before opening a pull request, ensure every gate passes:

```bash
python -W error::SyntaxWarning -m compileall -q benchmarks demos docs tests .
ruff check .
pytest tests/ -q
```

Important scientific-integrity rules enforced by `tests/`:
1. **No unlabeled retractions:** Never delete superseded claims silently — cross them out (`~~...~~`) with explicit correction notes tracked in `docs/RETRACTIONS.json` (`tests/test_retraction_residue.py`).
2. **No count drift:** Canonical retraction, narrowing, and case totals are derived directly from `docs/RETRACTIONS.json` and `docs/METODOLOJI_KATALOG.md` (`tests/test_count_consistency.py`).
3. **Matched compute budgets:** Any adaptive vs fixed comparison must verify matched per-task budgets (`tests/test_budget_matching.py`).
