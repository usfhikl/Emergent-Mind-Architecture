"""
Experiment 5: Classical vs. hybrid (quantum-coupled) comparison.

Hypothesis
----------
Enabling the quantum layer (non-zero coupling) changes the system's
behavioral statistics relative to the classical-only core, given
otherwise identical configuration/seed -- i.e. the quantum contribution
is not behaviorally inert.

Setup
-----
Build a ClassicalCore and a HybridCore with coupling in {0.0, 0.3, 0.8}
(coupling=0.0 is a numerical-equivalence control -- see
`tests/test_hybrid_core.py::test_zero_coupling_hybrid_close_to_classical_dynamics`),
all sharing the same base seed/config, run on an identical input
sequence, and compare behavioral summary statistics.

Metrics
-------
Full `evaluation.metrics.summarize` for each condition, plus rolling
acceptance-rate curves (plotted for visual comparison).

Expected observations
----------------------
coupling=0.0 hybrid statistics match the classical core numerically;
coupling=0.3 and coupling=0.8 increasingly diverge, in particular in
rejection_rate and preference_persistence, though the direction of the
effect is not assumed in advance -- this experiment characterizes it
empirically rather than asserting quantum computation makes the system
"better" or "smarter" in any sense.

Limitations
-----------
Uses the NullQuantumBackend approximation unless qiskit or pennylane is
installed (see requirements-quantum.txt) -- the printed backend
description states which was actually used. Re-run with a real backend
installed to check whether entanglement (present in the qiskit/pennylane
circuits, absent in the null approximation) further changes the result.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ema.classical import ClassicalCore
from ema.hybrid import HybridCore
from ema.quantum.layer import QuantumLayerConfig
from ema.experiments.runner import run_sequence, repeat_candidates
from ema.visualization.plots import plot_comparison, rolling_acceptance_rate


def main(n_steps: int = 200, out_dir: str = "results"):
    seed = 11
    candidates = ["Red", "Green", "Blue"]
    sequence = repeat_candidates(candidates, n_steps)

    classical = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)
    classical_result = run_sequence(classical, sequence)

    hybrid_results = {}
    for coupling in (0.0, 0.3, 0.8):
        qcfg = QuantumLayerConfig(backend="auto", n_qubits=6, coupling=coupling, seed=seed)
        hybrid = HybridCore(seed=seed, state_dim=16, repr_dim=12, quantum_config=qcfg)
        print(f"coupling={coupling}: backend = {hybrid.describe_quantum_backend()}")
        hybrid_results[coupling] = run_sequence(hybrid, sequence)

    summary = {
        "classical": classical_result["metrics"],
        **{f"hybrid_coupling_{c}": r["metrics"] for c, r in hybrid_results.items()},
    }

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exp5_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    series = {"classical": rolling_acceptance_rate(classical_result["outputs"])}
    for c, r in hybrid_results.items():
        series[f"hybrid(coupling={c})"] = rolling_acceptance_rate(r["outputs"])

    plot_comparison(
        series, os.path.join(out_dir, "exp5_rolling_acceptance_rate.png"),
        title="Rolling acceptance rate: classical vs hybrid", ylabel="acceptance rate (window=20)",
    )

    for label, m in summary.items():
        print(f"{label}: rejection_rate={m['rejection_rate']:.3f} entropy={m['decision_entropy']:.3f}")

    print(f"Saved results and figure to {out_dir}/")


if __name__ == "__main__":
    main()
