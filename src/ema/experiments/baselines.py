"""
Baselines for comparison against ClassicalCore / HybridCore.

Every baseline exposes the same `.choose(candidates) -> output` and
`.step(candidates) -> Decision` interface as the cognitive cores, so
experiment code can treat them interchangeably with `evaluation.metrics`.

Baselines provided:

  - DeterministicRuleBaseline: always picks a fixed rule (e.g. "first
    candidate", or "accept iff single input"). Used to confirm the
    cognitive cores are NOT reducible to a trivial rule.
  - RandomBaseline: uniform random selection/rejection. Used to confirm
    the cognitive cores are NOT reducible to noise (e.g. via
    `temporal_consistency` and `preference_persistence`, which should be
    near chance level for this baseline but well above chance for the
    cognitive cores if stable preferences emerge).
  - StateMachineBaseline: a small fixed finite-state machine with
    hand-written transition rules -- a classical-but-structured
    comparison point (deterministic, history-sensitive, but NOT
    self-organizing / NOT plastic).
  - BanditBaseline: a minimal epsilon-greedy multi-armed-bandit
    reinforcement-learning baseline that DOES adapt over time, but via
    an explicit scalar reward signal (here, a synthetic "self-reward" of
    +1 for accept / -1 for reject, mirroring what the cognitive core's
    Hebbian update uses) -- included to check whether the cognitive
    core's richer dynamics produce qualitatively different behavior from
    the simplest possible adaptive alternative.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from ema.core.types import Candidate, Decision


class DeterministicRuleBaseline:
    """Always selects the first candidate (or accepts, for N=1)."""

    def step(self, candidates: Sequence[Candidate]) -> Decision:
        return Decision(candidates=list(candidates), selected_index=0, scores=[1.0] + [0.0] * (len(candidates) - 1), confidence=1.0)

    def choose(self, candidates: Sequence[Candidate]):
        return self.step(candidates).as_output()


class RandomBaseline:
    def __init__(self, seed: Optional[int] = None, reject_probability: float = 0.3):
        self.rng = random.Random(seed)
        self.reject_probability = reject_probability

    def step(self, candidates: Sequence[Candidate]) -> Decision:
        n = len(candidates)
        if self.rng.random() < self.reject_probability:
            idx = None
        else:
            idx = self.rng.randrange(n)
        scores = [self.rng.random() for _ in range(n)]
        return Decision(candidates=list(candidates), selected_index=idx, scores=scores, confidence=0.0)

    def choose(self, candidates: Sequence[Candidate]):
        return self.step(candidates).as_output()


class StateMachineBaseline:
    """A tiny fixed finite-state machine: 3 states (CAUTIOUS, NEUTRAL,
    EAGER) with hand-written transition rules based on the outcome of
    the previous decision. Deterministic and history-sensitive, but the
    transition table and acceptance rule are fully specified by the
    developer -- the key contrast with the cognitive cores."""

    STATES = ["CAUTIOUS", "NEUTRAL", "EAGER"]

    def __init__(self):
        self.state_idx = 1  # start NEUTRAL

    def step(self, candidates: Sequence[Candidate]) -> Decision:
        state = self.STATES[self.state_idx]
        n = len(candidates)
        if state == "CAUTIOUS":
            idx = None
        elif state == "NEUTRAL":
            idx = 0 if n == 1 else None
        else:  # EAGER
            idx = 0

        accepted = idx is not None
        # Hand-written transition rule.
        if accepted:
            self.state_idx = min(self.state_idx + 1, len(self.STATES) - 1)
        else:
            self.state_idx = max(self.state_idx - 1, 0)

        scores = [1.0 if i == idx else 0.0 for i in range(n)]
        return Decision(candidates=list(candidates), selected_index=idx, scores=scores, confidence=1.0)

    def choose(self, candidates: Sequence[Candidate]):
        return self.step(candidates).as_output()


class BanditBaseline:
    """Minimal epsilon-greedy bandit over a growing set of "arms" keyed
    by candidate identity (via repr()). Adapts via an explicit scalar
    self-reward (+1 accept-equivalent / -1 reject-equivalent), which is
    a fundamentally different (and much simpler) update mechanism than
    the cognitive cores' representation-space Hebbian plasticity."""

    def __init__(self, seed: Optional[int] = None, epsilon: float = 0.1):
        self.rng = random.Random(seed)
        self.epsilon = epsilon
        self.q_values: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    def _key(self, candidate: Candidate) -> str:
        return repr(candidate)

    def step(self, candidates: Sequence[Candidate]) -> Decision:
        keys = [self._key(c) for c in candidates]
        for k in keys:
            self.q_values.setdefault(k, 0.0)
            self.counts.setdefault(k, 0)

        if self.rng.random() < self.epsilon:
            idx = self.rng.randrange(len(candidates))
        else:
            idx = max(range(len(candidates)), key=lambda i: self.q_values[keys[i]])

        best_q = self.q_values[keys[idx]]
        accept = best_q >= 0.0
        selected_index = idx if accept else None

        scores = [self.q_values[k] for k in keys]
        decision = Decision(candidates=list(candidates), selected_index=selected_index, scores=scores, confidence=abs(best_q))

        reward = 1.0 if accept else -1.0
        k = keys[idx]
        self.counts[k] += 1
        step_size = 1.0 / self.counts[k]
        self.q_values[k] += step_size * (reward - self.q_values[k])

        return decision

    def choose(self, candidates: Sequence[Candidate]):
        return self.step(candidates).as_output()
