"""
Experiment 4: State perturbation experiment.

Hypothesis
----------
A small perturbation to the internal state vector (not the input) can
change subsequent decisions, and the magnitude of behavioral divergence
grows with perturbation size -- demonstrating that decisions are
genuinely a function of the internal state (not just the input stream),
while also characterizing how sensitive/chaotic the dynamics are.

Setup
-----
Run a core for a warm-up period, snapshot it, then create several
perturbed clones with Gaussian noise of increasing magnitude
(epsilon in {0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 3.0}) added to the state
vector. For each epsilon > 0, draw several independent noise directions
(n_trials) and average the resulting divergence, since a single random
direction at a given magnitude may or may not cross a decision boundary
-- averaging characterizes the *typical* sensitivity at that magnitude
rather than the outcome of one arbitrary draw.

Metrics
-------
`history_dependence` between each perturbed run and the epsilon=0.0
control (lower = more divergence), averaged over `n_trials` independent
noise draws per epsilon and reported per epsilon.

Expected observations
----------------------
Divergence from the control should be a roughly monotonically
increasing (though not necessarily smooth) function of epsilon,
confirming the state has a genuine causal role and the system is
sensitive to (but not necessarily chaotically unstable for) small state
changes.

Limitations
-----------
This is a black-box behavioral probe, not a Lyapunov-exponent style
formal chaos analysis. A more rigorous dynamical-systems characterization
is left to future work (see docs/roadmap.md).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ema.classical import ClassicalCore
from ema.experiments.runner import run_sequence, repeat_candidates
from ema.evaluation.metrics import history_dependence


def main(warmup_steps: int = 30, probe_steps: int = 60, n_trials: int = 8, out_path: str = "results/exp4_results.json"):
    seed = 7
    base_core = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)
    run_sequence(base_core, repeat_candidates(["A", "B", "C"], warmup_steps))
    base_snapshot = base_core.snapshot()

    probe_sequence = repeat_candidates(["A", "B", "C"], probe_steps)
    epsilons = [0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 3.0]

    control_core = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)
    control_core.restore(base_snapshot)
    control_outputs = run_sequence(control_core, probe_sequence)["outputs"]

    results = {"0.0": {"divergence_from_control_mean": 0.0, "divergence_from_control_trials": [0.0], "outputs_example": control_outputs}}

    for eps in epsilons:
        if eps == 0.0:
            continue
        divergences = []
        example_outputs = None
        for trial in range(n_trials):
            # Independent RNG per (epsilon, trial) -- avoids silently
            # reusing a single shared draw sequence, which would make
            # results depend on iteration order rather than epsilon.
            rng = np.random.default_rng(hash((eps, trial)) % (2**32))
            clone = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)
            clone.restore(base_snapshot)
            clone.state.vector = clone.state.vector + rng.normal(scale=eps, size=clone.state.vector.shape)

            outputs = run_sequence(clone, probe_sequence)["outputs"]
            divergences.append(1.0 - history_dependence(control_outputs, outputs))
            if trial == 0:
                example_outputs = outputs

        results[str(eps)] = {
            "divergence_from_control_mean": float(np.mean(divergences)),
            "divergence_from_control_trials": divergences,
            "outputs_example": example_outputs,
        }
        print(
            f"epsilon={eps:<6} mean_divergence_from_control={np.mean(divergences):.3f} "
            f"(min={min(divergences):.3f}, max={max(divergences):.3f}, n_trials={n_trials})"
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
