"""
Experiment 3: History-dependent decision behavior (path dependence).

Hypothesis
----------
Two cores with IDENTICAL configuration/seed, driven through two
DIFFERENT initial input histories (a "priming" phase), will behave
differently on an identical subsequent probe sequence -- i.e. the
system's behavior depends on its path through input space, not just its
current input.

Setup
-----
Two cores, same seed/config. Core A is primed for 50 steps with
candidate set ["A", "B", "C"]; Core B is primed for 50 steps with
candidate set ["X", "Y", "Z"] (disjoint representations). Both are then
run on the SAME probe sequence (50 steps of ["A", "B", "C"]) and their
probe-phase outputs are compared.

Metrics
-------
`evaluation.metrics.history_dependence(outputs_a, outputs_b)`: fraction
of matching outputs during the probe phase. A value near 1.0 would mean
history had little effect; a lower value indicates path dependence.

Expected observations
----------------------
Probe-phase outputs diverge from each other (history_dependence
substantially below 1.0), despite both cores facing the exact same
probe input and starting from the same config/seed.

Limitations
-----------
This shows path dependence but does not, by itself, distinguish
"meaningful" divergence from divergence caused by chaotic sensitivity to
small numerical differences alone (see Experiment 4, which specifically
probes sensitivity to small perturbations).
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ema.classical import ClassicalCore
from ema.experiments.runner import run_sequence, repeat_candidates
from ema.evaluation.metrics import history_dependence


def main(prime_steps: int = 50, probe_steps: int = 50, out_path: str = "results/exp3_results.json"):
    seed = 42
    core_a = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)
    core_b = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)

    run_sequence(core_a, repeat_candidates(["A", "B", "C"], prime_steps))
    run_sequence(core_b, repeat_candidates(["X", "Y", "Z"], prime_steps))

    probe_sequence = repeat_candidates(["A", "B", "C"], probe_steps)
    probe_a = run_sequence(core_a, probe_sequence)
    probe_b = run_sequence(core_b, probe_sequence)

    dependence = history_dependence(probe_a["outputs"], probe_b["outputs"])

    result = {
        "history_dependence_match_fraction": dependence,
        "probe_outputs_a": probe_a["outputs"],
        "probe_outputs_b": probe_b["outputs"],
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"History-dependence match fraction: {dependence:.3f} (1.0 = no path dependence)")
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
