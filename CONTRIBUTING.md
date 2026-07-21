# Contributing

Thanks for your interest in Emergent Mind Architecture (EMA). This is a
research prototype; contributions that keep it scientifically honest,
modular, and reproducible are especially welcome.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-quantum.txt   # optional
pip install -e ".[dev]"
```

## Before opening a PR

```bash
pytest tests/ -v
ruff check src/ tests/ experiments/
mypy src/ema
```

## Design principles to preserve

1. **No hardcoded candidate preferences.** Any change that introduces a
   lookup table, priority list, or per-candidate special case in the
   decision path will be rejected — this is the central constraint of
   the project.
2. **No randomness as the core decision mechanism.** Stochasticity may
   enter only through explicitly-labeled sources (e.g. an opt-in
   shot-based quantum measurement mode), never as the primary
   mechanism by which a candidate is chosen.
3. **Every new mechanism needs a docstring explaining its research
   rationale**, not just what it does — see any existing module for the
   expected style.
4. **New experiments follow the existing template**: hypothesis, setup,
   variables, metrics, expected observations, limitations (see any
   `experiments/expN_*.py` file).
5. **No claims about consciousness, sentience, or free will** anywhere
   in code comments, docs, or experiment writeups.

## Adding a new quantum backend

Implement the `QuantumBackend` interface (`src/ema/quantum/backend.py`):
`is_available()`, `evolve_and_measure(...)`, `update_after_decision(...)`,
and expose a `theta` attribute (used by the default
`snapshot_params`/`restore_params` implementations). Register it in
`BACKEND_REGISTRY`. Document, in the module docstring, exactly what the
circuit does and does not do (following the existing Qiskit/PennyLane
backend docstrings).

## Reporting issues

Please include: Python version, whether qiskit/pennylane are installed,
the exact config/seed used, and (if behavioral) the output of
`ema.evaluation.metrics.summarize` for the run in question.
