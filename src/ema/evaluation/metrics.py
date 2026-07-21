"""
Evaluation metrics for decision sequences.

All metrics operate on a `List[StepRecord]` (e.g. `core.history` or
`memory.episodic`) and return plain Python floats/dicts so they can be
logged, plotted, or serialized without further dependencies.

Note on "entropy": we use Shannon entropy only where it is mathematically
well-defined -- i.e. over an explicit empirical distribution we construct
(such as the distribution of selected candidate indices in a fixed-size
candidate set across repeated trials). We do NOT use it as a synonym for
"disorder" or "complexity" in an unqualified way.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

from ema.core.types import StepRecord


def rejection_rate(history: Sequence[StepRecord]) -> float:
    if not history:
        return float("nan")
    return float(np.mean([1.0 if r.decision.rejected else 0.0 for r in history]))


def choice_diversity(history: Sequence[StepRecord]) -> float:
    """Fraction of distinct *selected* outputs among all non-rejected
    decisions, normalized by the number of distinct candidates ever
    offered. 1.0 = every candidate was chosen at least as often as any
    other in the limit; low values indicate collapse onto a narrow set
    of favored candidates."""
    selected = [
        repr(r.decision.selected_candidate) for r in history if not r.decision.rejected
    ]
    if not selected:
        return float("nan")
    return len(set(selected)) / len(selected)


def decision_entropy(history: Sequence[StepRecord]) -> float:
    """Shannon entropy (bits) of the empirical distribution over outputs
    (including rejection as its own outcome "0"/None)."""
    outputs = [
        "REJECT" if r.decision.rejected else repr(r.decision.selected_candidate)
        for r in history
    ]
    if not outputs:
        return float("nan")
    counts = Counter(outputs)
    n = len(outputs)
    probs = np.array([c / n for c in counts.values()])
    return float(-np.sum(probs * np.log2(probs)))


def temporal_consistency(history: Sequence[StepRecord], window: int = 10) -> float:
    """Fraction of consecutive-window pairs with the same *majority*
    outcome, as a coarse measure of short-term stability of behavior."""
    if len(history) < 2 * window:
        return float("nan")
    outputs = [
        "REJECT" if r.decision.rejected else repr(r.decision.selected_candidate)
        for r in history
    ]
    n_windows = len(outputs) // window
    majorities = []
    for i in range(n_windows):
        chunk = outputs[i * window : (i + 1) * window]
        majorities.append(Counter(chunk).most_common(1)[0][0])
    matches = sum(1 for a, b in zip(majorities, majorities[1:]) if a == b)
    return matches / max(1, len(majorities) - 1)


def preference_persistence(history: Sequence[StepRecord], window: int = 20) -> float:
    """How often the most-recently-favored candidate (mode of the last
    `window` non-rejected decisions) matches the favored candidate in the
    window immediately before it. Returns NaN if not enough data."""
    selected = [
        repr(r.decision.selected_candidate) for r in history if not r.decision.rejected
    ]
    if len(selected) < 2 * window:
        return float("nan")
    matches = 0
    total = 0
    for i in range(window, len(selected) - window, window):
        prev_mode = Counter(selected[i - window : i]).most_common(1)[0][0]
        curr_mode = Counter(selected[i : i + window]).most_common(1)[0][0]
        matches += int(prev_mode == curr_mode)
        total += 1
    return matches / total if total > 0 else float("nan")


def state_sensitivity(state_trajectory: np.ndarray) -> float:
    """Mean step-to-step L2 displacement of the state vector -- how much
    the internal state moves per step, a coarse activity measure."""
    if state_trajectory.shape[0] < 2:
        return float("nan")
    diffs = np.diff(state_trajectory, axis=0)
    return float(np.mean(np.linalg.norm(diffs, axis=1)))


def history_dependence(outputs_a: Sequence, outputs_b: Sequence) -> float:
    """Fraction of matching outputs between two decision sequences run
    from different histories on the same subsequent input sequence.
    1.0 = history had no effect (identical behavior); 0.0 = fully
    divergent behavior. Used to quantify path dependence (Experiment 3)."""
    n = min(len(outputs_a), len(outputs_b))
    if n == 0:
        return float("nan")
    matches = sum(1 for a, b in zip(outputs_a[:n], outputs_b[:n]) if a == b)
    return matches / n


def predictability_by_last_output(history: Sequence[StepRecord]) -> float:
    """Accuracy of the trivial predictor 'repeat the last output' --
    used as a simple-rule baseline for Experiment 6 (can a naive
    observer predict the system?). Values near chance level (1/N for N
    roughly-equiprobable outcomes) indicate the naive rule fails to
    capture the dynamics; values near 1.0 indicate a nearly static or
    highly repetitive system."""
    outputs = [
        "REJECT" if r.decision.rejected else repr(r.decision.selected_candidate)
        for r in history
    ]
    if len(outputs) < 2:
        return float("nan")
    correct = sum(1 for a, b in zip(outputs, outputs[1:]) if a == b)
    return correct / (len(outputs) - 1)


def summarize(history: Sequence[StepRecord], state_trajectory: np.ndarray = None) -> dict:
    result = {
        "n_steps": len(history),
        "rejection_rate": rejection_rate(history),
        "choice_diversity": choice_diversity(history),
        "decision_entropy": decision_entropy(history),
        "temporal_consistency": temporal_consistency(history),
        "preference_persistence": preference_persistence(history),
        "predictability_by_last_output": predictability_by_last_output(history),
    }
    if state_trajectory is not None:
        result["state_sensitivity"] = state_sensitivity(state_trajectory)
    return result
