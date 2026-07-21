"""
Experiment 2: Multiple candidates with possible selection or total
rejection.

Hypothesis
----------
When repeatedly offered the same fixed candidate SET, the system (a)
uses the rejection option (output 0) at a non-trivial rate (neither
~0% nor ~100%), and (b) does not select candidates uniformly at random
-- selection frequency should deviate from 1/N per candidate in a way
that is stable enough to distinguish from the RandomBaseline.

Setup
-----
Candidate set = ["Alpha", "Beta", "Gamma", "Delta"], run for 300 steps,
compare ClassicalCore against RandomBaseline (with a matched rejection
probability) and DeterministicRuleBaseline.

Metrics
-------
choice_diversity, rejection_rate, decision_entropy, selection frequency
histogram (saved as a figure).

Expected observations
----------------------
ClassicalCore's selection distribution is non-uniform and its
choice_diversity typically differs from RandomBaseline's, while its
rejection_rate is bounded away from the extremes (0 or 1) most of the
time, unlike DeterministicRuleBaseline (rejection_rate = 0 always).

Limitations
-----------
"Non-uniform" is observed here, not proven to be non-random by a formal
statistical test; Experiment 6 addresses predictability more rigorously.
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ema.classical import ClassicalCore
from ema.experiments.baselines import RandomBaseline, DeterministicRuleBaseline
from ema.experiments.runner import run_sequence, repeat_candidates
from ema.visualization.plots import plot_selection_frequency


def main(n_steps: int = 300, out_dir: str = "results"):
    candidates = ["Alpha", "Beta", "Gamma", "Delta"]
    sequence = repeat_candidates(candidates, n_steps)

    core = ClassicalCore(seed=0, state_dim=16, repr_dim=12)
    core_result = run_sequence(core, sequence)

    random_baseline = RandomBaseline(seed=0, reject_probability=0.25)
    random_result = run_sequence(random_baseline, sequence)

    rule_baseline = DeterministicRuleBaseline()
    rule_result = run_sequence(rule_baseline, sequence)

    os.makedirs(out_dir, exist_ok=True)
    summary = {
        "cognitive_core": core_result["metrics"],
        "random_baseline": random_result["metrics"],
        "deterministic_rule_baseline": rule_result["metrics"],
    }
    with open(os.path.join(out_dir, "exp2_results.json"), "w") as f:
        json.dump(summary, f, indent=2)

    plot_selection_frequency(
        core_result["outputs"], os.path.join(out_dir, "exp2_selection_frequency_core.png"),
        title="ClassicalCore selection frequency",
    )
    plot_selection_frequency(
        random_result["outputs"], os.path.join(out_dir, "exp2_selection_frequency_random.png"),
        title="RandomBaseline selection frequency",
    )

    for label, res in [("cognitive_core", core_result), ("random_baseline", random_result), ("rule_baseline", rule_result)]:
        m = res["metrics"]
        print(f"{label}: rejection_rate={m['rejection_rate']:.3f} choice_diversity={m['choice_diversity']} entropy={m['decision_entropy']:.3f}")

    print(f"Saved results and figures to {out_dir}/")


if __name__ == "__main__":
    main()
