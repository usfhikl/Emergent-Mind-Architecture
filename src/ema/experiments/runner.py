"""
Generic experiment-running utilities.

`run_sequence` drives any core/baseline (anything exposing `.step`) over
a sequence of candidate-sets and returns the resulting history plus a
metrics summary, so each numbered experiment script in `experiments/`
can stay focused on *setup* (what sequence of inputs, what
manipulation) rather than boilerplate.
"""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

from ema.evaluation import metrics as M


def run_sequence(core: Any, candidate_sequence: Sequence[Sequence]) -> dict:
    """Run `core` for one step per element of `candidate_sequence`.

    Returns a dict with:
      - "outputs": list of external-facing outputs (0/1/candidate)
      - "history": list of Decision objects
      - "state_trajectory": np.ndarray (n_steps, state_dim) if the core
        exposes `.state.vector` (cognitive cores do; baselines don't).
      - "metrics": summary dict from evaluation.metrics.summarize
    """
    outputs = []
    decisions = []
    state_traj = []
    has_state = hasattr(core, "state") and hasattr(core.state, "vector")

    for candidates in candidate_sequence:
        decision = core.step(candidates)
        outputs.append(decision.as_output())
        decisions.append(decision)
        if has_state:
            state_traj.append(core.state.vector.copy())

    state_trajectory = np.array(state_traj) if state_traj else None

    if hasattr(core, "history"):
        history_for_metrics = core.history[-len(candidate_sequence):]
    else:
        # Baselines don't keep a StepRecord history; build a minimal
        # shim compatible with evaluation.metrics (which only reads
        # `.decision`).
        from ema.core.types import StepRecord

        history_for_metrics = [
            StepRecord(step_index=i, input_candidates=list(cs), decision=d, state_snapshot=None)
            for i, (cs, d) in enumerate(zip(candidate_sequence, decisions))
        ]

    summary = M.summarize(history_for_metrics, state_trajectory)

    return {
        "outputs": outputs,
        "history": decisions,
        "state_trajectory": state_trajectory,
        "metrics": summary,
    }


def repeat_candidates(candidates: Sequence, n_steps: int) -> List[Sequence]:
    """Repeat the same candidate set for n_steps -- the basic input
    pattern used by Experiments 1, 2, 7, 8, 9."""
    return [list(candidates) for _ in range(n_steps)]
