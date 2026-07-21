"""
Experiment 1: Repeated single-value accept/reject decisions.

Hypothesis
----------
A ClassicalCore repeatedly offered the SAME single candidate will not
settle into a permanently fixed accept-forever or reject-forever
response; instead its output will show structure (runs, oscillation, or
drift) driven by its own internal homeostatic dynamics (arousal +
Hebbian plasticity), because the acceptance threshold is a moving
target, not a static comparison.

Setup
-----
Run N=200 steps, presenting `["probe"]` every step, for several random
seeds. Record the full 0/1 sequence.

Variables
---------
- seed (5 independent runs)
- n_steps = 200

Metrics
-------
- rejection_rate
- decision_entropy (2 possible outcomes: accept/reject)
- predictability_by_last_output (naive "repeat last" predictor accuracy)
- longest run length of consecutive identical outputs

Expected observations
----------------------
Rejection rate varies substantially across seeds (not fixed at, e.g.,
exactly 50%); entropy is neither 0 (fully static) nor at the
theoretical max for i.i.d. coin flips in every run, reflecting
autocorrelated (non-i.i.d.) structure.

Limitations
-----------
With only two possible outputs, many statistics have limited resolution.
This experiment is a coarse sanity check, not a strong test of
architectural richness -- see Experiment 2 onward for multi-candidate
behavior with more resolution.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ema.classical import ClassicalCore
from ema.experiments.runner import run_sequence, repeat_candidates
from ema.evaluation import metrics as M


def longest_run(outputs):
    best = cur = 1
    for a, b in zip(outputs, outputs[1:]):
        cur = cur + 1 if a == b else 1
        best = max(best, cur)
    return best


def main(n_steps: int = 200, seeds=(0, 1, 2, 3, 4), out_path: str = "results/exp1_results.json"):
    all_results = {}
    for seed in seeds:
        core = ClassicalCore(seed=seed, state_dim=16, repr_dim=12)
        sequence = repeat_candidates(["probe"], n_steps)
        result = run_sequence(core, sequence)
        outputs = result["outputs"]
        all_results[f"seed_{seed}"] = {
            "rejection_rate": M.rejection_rate(core.history),
            "decision_entropy_bits": M.decision_entropy(core.history),
            "predictability_by_last_output": M.predictability_by_last_output(core.history),
            "longest_run": longest_run(outputs),
            "outputs": outputs,
        }
        print(
            f"seed={seed}: rejection_rate={all_results[f'seed_{seed}']['rejection_rate']:.3f} "
            f"entropy={all_results[f'seed_{seed}']['decision_entropy_bits']:.3f} bits "
            f"longest_run={all_results[f'seed_{seed}']['longest_run']}"
        )

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
