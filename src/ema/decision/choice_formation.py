"""
Choice Formation Layer.

Implements D_t = H(X_t, S_t, M_t, internal dynamics) WITHOUT H being a
hardcoded preference rule.

Two stages:

1. Resonance scoring
   Each candidate representation x_i is projected through a resonance
   matrix R (state_dim x repr_dim) and compared (dot product) against
   the current internal state S_t:

       score_i = < S_t , R @ x_i >

   R is initialized randomly and is the SAME matrix across all
   candidates -- it has no notion of candidate identity. It is slowly
   updated (Hebbian-style, in `update_after_decision`) toward whatever
   the system itself decided, exactly mirroring `InternalState`'s
   plasticity. This is what allows stable, self-consistent preferences
   for particular *regions of representation space* to emerge over
   many steps, without ever encoding a preference for a specific
   candidate value.

2. Competitive lateral-inhibition dynamics
   Raw scores are not simply argmax'd. Instead we run a few steps of a
   classic competitive-network relaxation (lateral inhibition: each
   unit's activity suppresses the others, proportional to their current
   activity), a standard mechanism in computational neuroscience for
   turning graded evidence into a discrete choice through recurrent
   competition rather than a single arithmetic comparison. This lets
   multiple internal "candidate evaluations" interact before a decision
   emerges, as required by the project's design principle.

   After relaxation, the winning unit must clear an ACCEPTANCE
   THRESHOLD (informed by `arousal` from the Internal State Layer) to be
   selected; otherwise all candidates are rejected. The single-candidate
   accept/reject case is handled by the same mechanism with N=1: the
   "competition" degenerates to a threshold test against the state's own
   bias.

No random sampling is used anywhere in this module -- the process is a
deterministic function of (S_t, R, candidate representations, arousal).
Any variability across repeated calls comes entirely from S_t and R
having changed due to prior steps (or from an explicitly quantum
backend's measurement, which enters *before* this layer, as an additive
term in S_t -- see `hybrid/hybrid_core.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ema.core.types import Candidate, Decision


@dataclass
class ChoiceFormationConfig:
    state_dim: int = 24
    repr_dim: int = 16
    inhibition_strength: float = 0.6
    relaxation_steps: int = 12
    relaxation_rate: float = 0.3
    base_threshold: float = 0.15
    arousal_threshold_gain: float = 0.25
    hebbian_rate: float = 0.01
    seed: Optional[int] = None


class ChoiceFormation:
    def __init__(self, config: ChoiceFormationConfig = ChoiceFormationConfig()):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.R = self.rng.normal(
            scale=1.0 / np.sqrt(config.repr_dim), size=(config.state_dim, config.repr_dim)
        )
        self._last_reprs: Optional[np.ndarray] = None
        self._last_winner_repr: Optional[np.ndarray] = None

    def _score(self, state_vector: np.ndarray, reprs: np.ndarray) -> np.ndarray:
        projected = reprs @ self.R.T  # (N, state_dim)
        return projected @ state_vector  # (N,)

    def _relax(self, raw_scores: np.ndarray) -> np.ndarray:
        """Competitive lateral-inhibition relaxation.

        activity_i(k+1) = relu( raw_scores_i
                                 - inhibition * sum_{j != i} activity_j(k) )
        run for a fixed number of steps, then rate-limited toward that
        target each step (a discretized competitive network).
        """
        cfg = self.config
        n = raw_scores.shape[0]
        activity = np.clip(raw_scores, 0, None)
        if n == 1:
            return activity
        ones_minus_eye = np.ones((n, n)) - np.eye(n)
        for _ in range(cfg.relaxation_steps):
            inhibition = cfg.inhibition_strength * (ones_minus_eye @ activity)
            target = np.clip(raw_scores - inhibition, 0, None)
            activity = activity + cfg.relaxation_rate * (target - activity)
        return activity

    def decide(
        self,
        candidates: Sequence[Candidate],
        reprs: np.ndarray,
        state_vector: np.ndarray,
        arousal: float,
    ) -> Decision:
        if reprs.shape[0] != len(candidates):
            raise ValueError("Number of representations must match number of candidates")

        raw_scores = self._score(state_vector, reprs)
        activity = self._relax(raw_scores)
        self._last_reprs = reprs

        winner_idx = int(np.argmax(activity))
        winner_activity = float(activity[winner_idx])
        others = np.delete(activity, winner_idx)
        runner_up = float(np.max(others)) if others.size > 0 else 0.0
        margin = winner_activity - runner_up

        # Threshold shifts with arousal: after a run of rejections,
        # arousal rises (see InternalState.update_after_decision),
        # lowering the bar for acceptance; after acceptances, arousal
        # falls, raising the bar. This is the homeostatic mechanism
        # referenced in the state module, expressed here as the actual
        # decision boundary.
        threshold = self.config.base_threshold - self.config.arousal_threshold_gain * arousal

        if winner_activity > threshold:
            selected_index: Optional[int] = winner_idx
            self._last_winner_repr = reprs[winner_idx]
        else:
            selected_index = None
            self._last_winner_repr = reprs[winner_idx]  # still used for plasticity target

        # Confidence: bounded, monotonic function of (margin, distance
        # from threshold). Purely descriptive / for analysis.
        confidence = float(
            np.tanh(max(margin, 0.0) + max(winner_activity - threshold, 0.0))
        )

        return Decision(
            candidates=list(candidates),
            selected_index=selected_index,
            scores=activity.tolist(),
            confidence=confidence,
            metadata={
                "raw_scores": raw_scores.tolist(),
                "threshold": threshold,
                "arousal": arousal,
                "margin": margin,
            },
        )

    def update_after_decision(self, state_vector: np.ndarray, accepted: bool) -> None:
        """Hebbian-style update of the resonance matrix R, mirroring
        `InternalState.update_after_decision`. Uses the representation of
        whichever candidate WON the competition (regardless of whether it
        was ultimately accepted) as the plasticity target, since that is
        the representation the state most strongly resonated with."""
        if self._last_winner_repr is None:
            return
        sign = 1.0 if accepted else -1.0
        outer = np.outer(state_vector, self._last_winner_repr)
        self.R = self.R + self.config.hebbian_rate * sign * outer
        norm = np.linalg.norm(self.R)
        max_norm = 4.0 * np.sqrt(self.config.state_dim)
        if norm > max_norm:
            self.R *= max_norm / norm

    def snapshot(self) -> dict:
        return {"R": self.R.copy()}

    def restore(self, snapshot: dict) -> None:
        self.R = snapshot["R"].copy()
