"""
Internal State Layer.

Implements S_t, the compact evolving internal state of the cognitive
core, and its transition function F:

    S_(t+1) = F(S_t, X_t, M_t, D_t)

Design rationale
-----------------
We use a *leaky, nonlinear recurrent dynamical system* (a reservoir-style
state), not a dictionary of preferences:

    S_(t+1) = (1 - leak) * S_t
              + leak * tanh( W_rec @ S_t + W_in @ x_bar_t + b_mem + bias )

where:
  - W_rec is a fixed random recurrent matrix, rescaled to a target
    spectral radius (controls how strongly the state's own history
    shapes its future -- the "inertia" of the system).
  - W_in projects the mean candidate representation x_bar_t (from the
    Representation Layer) into state space.
  - b_mem is a feedback term supplied by the Memory Layer (a function of
    long-term history), NOT a lookup keyed on candidate identity.
  - bias is a slowly-varying self-modulated term ("arousal") that shifts
    with the recent acceptance/rejection rate, discouraging the system
    from collapsing into "always accept" or "always reject" without
    hardcoding any specific rate.

Critically, W_in is not frozen: after each decision, a small Hebbian-style
update nudges W_in in the direction that would have made the state
resonate more strongly with the *outcome* the system itself produced
(whatever that outcome was -- we do not push it toward any externally
supplied "correct" answer). This is what allows path dependence and
"developing preferences" to emerge without the developer specifying what
those preferences should be.

This is intentionally a small, interpretable dynamical system rather than
a deep network: the goal is a system whose emergent behavior can be
studied, not a black box whose scale is mistaken for depth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


def _make_recurrent_matrix(dim: int, spectral_radius: float, rng: np.random.Generator) -> np.ndarray:
    W = rng.normal(size=(dim, dim))
    eigvals = np.linalg.eigvals(W)
    current_radius = np.max(np.abs(eigvals))
    if current_radius > 0:
        W = W * (spectral_radius / current_radius)
    return W


@dataclass
class InternalStateConfig:
    dim: int = 24
    leak: float = 0.35
    spectral_radius: float = 0.9
    input_scale: float = 1.0
    arousal_rate: float = 0.05
    hebbian_rate: float = 0.01
    seed: Optional[int] = None


class InternalState:
    """Evolving internal state S_t of the cognitive core."""

    def __init__(self, config: InternalStateConfig = InternalStateConfig()):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.vector = np.zeros(config.dim, dtype=float)
        self.W_rec = _make_recurrent_matrix(config.dim, config.spectral_radius, self.rng)
        # W_in maps representation-space vectors into state space. It is
        # initialized randomly and then SLOWLY self-modified -- it is
        # never hand-set to encode any candidate's identity or value.
        self.W_in = self.rng.normal(scale=1.0 / np.sqrt(config.dim), size=(config.dim, config.dim))
        # Arousal: scalar in roughly [-1, 1], shifts the acceptance
        # threshold over time based on recent decision history.
        self.arousal = 0.0
        self._step_count = 0

    def project_input(self, x_bar: np.ndarray) -> np.ndarray:
        """Project a (possibly different-dimensional) representation vector
        into state space via W_in, resizing if necessary."""
        if x_bar.shape[0] != self.W_in.shape[1]:
            # Representation dim != state dim: use a fixed deterministic
            # resize (zero-pad or truncate) rather than silently failing.
            resized = np.zeros(self.W_in.shape[1])
            n = min(x_bar.shape[0], resized.shape[0])
            resized[:n] = x_bar[:n]
            x_bar = resized
        return self.W_in @ x_bar

    def step(self, x_bar: np.ndarray, memory_bias: np.ndarray, quantum_contribution: Optional[np.ndarray] = None) -> np.ndarray:
        """Advance the state by one step given the current input summary
        and memory feedback.

        Returns the new state vector (also stored as `self.vector`).
        """
        cfg = self.config
        drive = self.config.input_scale * self.project_input(x_bar)
        recurrent = self.W_rec @ self.vector

        total = recurrent + drive + memory_bias + self.arousal
        if quantum_contribution is not None:
            total = total + quantum_contribution

        new_vector = (1 - cfg.leak) * self.vector + cfg.leak * np.tanh(total)
        self.vector = new_vector
        self._step_count += 1
        return self.vector

    def update_after_decision(self, x_bar: np.ndarray, accepted: bool) -> None:
        """Self-modify W_in and arousal after a decision is made.

        This is a Hebbian-style plasticity rule: strengthen the
        association between the current state and the input that was
        present when THIS system accepted/rejected it. It does not know
        or care what the "right" answer was -- there is none. It simply
        makes the system's own state more self-consistent over time,
        which is the mechanism by which preferences can emerge and
        persist (or be perturbed away).
        """
        cfg = self.config
        sign = 1.0 if accepted else -1.0
        outer = np.outer(self.vector, x_bar[: cfg.dim] if x_bar.shape[0] >= cfg.dim else np.pad(x_bar, (0, cfg.dim - x_bar.shape[0])))
        self.W_in = self.W_in + cfg.hebbian_rate * sign * outer
        # Keep W_in bounded to avoid runaway dynamics.
        norm = np.linalg.norm(self.W_in)
        max_norm = 4.0 * np.sqrt(cfg.dim)
        if norm > max_norm:
            self.W_in *= max_norm / norm

        # Arousal drifts toward -sign: after accepting, arousal decreases
        # (raising the bar for the next acceptance); after rejecting, it
        # increases (lowering the bar). This is a homeostatic mechanism
        # that prevents permanent collapse into always-accept /
        # always-reject, without hardcoding any target rate.
        target = -sign
        self.arousal += cfg.arousal_rate * (target - self.arousal)
        self.arousal = float(np.clip(self.arousal, -2.0, 2.0))

    def snapshot(self) -> dict:
        return {
            "vector": self.vector.copy(),
            "arousal": self.arousal,
            "step_count": self._step_count,
            "W_in": self.W_in.copy(),
        }

    def restore(self, snapshot: dict) -> None:
        self.vector = snapshot["vector"].copy()
        self.arousal = snapshot["arousal"]
        self._step_count = snapshot["step_count"]
        self.W_in = snapshot["W_in"].copy()
