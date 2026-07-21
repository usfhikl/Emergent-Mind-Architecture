"""
Memory Layer.

Implements M_t and its update function G:

    M_(t+1) = G(M_t, X_t, S_t, D_t)

Two components, deliberately kept separate:

1. Short-term episodic buffer
   A bounded FIFO of `StepRecord`s (candidates seen, decision made,
   state at the time). Used only for *analysis* (experiments,
   visualization, history-dependence metrics) -- it is NOT consulted by
   the decision mechanism directly, to avoid it becoming a disguised
   lookup table ("have I seen this exact input before? do what I did
   last time").

2. Long-term trace (the part that actually feeds back into cognition)
   A leaky-integrated vector `trace` in state space:

       trace_(t+1) = (1 - gamma) * trace_t + gamma * outcome_t * S_t

   where outcome_t is +1 if the step ended in acceptance/selection and
   -1 if it ended in rejection. This is a compressed, decaying summary
   of "what kinds of internal states have recently led to acceptance
   vs. rejection" -- a soft attractor, not a per-candidate record.

   A second, slower trace (`long_trace`, larger gamma denominator i.e.
   smaller gamma) captures longer-horizon drift, letting us distinguish
   short-term mood-like fluctuation from longer-term persistent
   preference formation (see experiments on preference persistence).

The memory bias fed back into the Internal State Layer is a fixed random
projection of these traces, `W_mem @ (alpha * trace + beta * long_trace)`
-- again a projection, not a keyed lookup.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional

import numpy as np

from ema.core.types import StepRecord


@dataclass
class MemoryConfig:
    dim: int = 24
    short_term_capacity: int = 500
    gamma_fast: float = 0.15
    gamma_slow: float = 0.02
    fast_weight: float = 0.6
    slow_weight: float = 0.4
    projection_scale: float = 1.0
    seed: Optional[int] = None


class Memory:
    """Short-term episodic buffer + long-term leaky-integrator traces."""

    def __init__(self, config: MemoryConfig = MemoryConfig()):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.episodic: Deque[StepRecord] = deque(maxlen=config.short_term_capacity)
        self.fast_trace = np.zeros(config.dim, dtype=float)
        self.slow_trace = np.zeros(config.dim, dtype=float)
        self.W_mem = self.rng.normal(scale=1.0 / np.sqrt(config.dim), size=(config.dim, config.dim))

    def bias_vector(self) -> np.ndarray:
        """Return the vector fed into the Internal State update this step."""
        cfg = self.config
        combined = cfg.fast_weight * self.fast_trace + cfg.slow_weight * self.slow_trace
        return cfg.projection_scale * (self.W_mem @ combined)

    def record(self, step_record: StepRecord, state_vector: np.ndarray) -> None:
        """Update memory after a decision has been made."""
        self.episodic.append(step_record)
        outcome = -1.0 if step_record.decision.rejected else 1.0
        cfg = self.config
        self.fast_trace = (1 - cfg.gamma_fast) * self.fast_trace + cfg.gamma_fast * outcome * state_vector
        self.slow_trace = (1 - cfg.gamma_slow) * self.slow_trace + cfg.gamma_slow * outcome * state_vector

    def recent(self, n: int = 10) -> List[StepRecord]:
        return list(self.episodic)[-n:]

    def acceptance_rate(self, window: int = 50) -> float:
        recs = self.recent(window)
        if not recs:
            return float("nan")
        return float(np.mean([0.0 if r.decision.rejected else 1.0 for r in recs]))

    def snapshot(self) -> dict:
        return {
            "fast_trace": self.fast_trace.copy(),
            "slow_trace": self.slow_trace.copy(),
            "W_mem": self.W_mem.copy(),
            "episodic": list(self.episodic),
        }

    def restore(self, snapshot: dict) -> None:
        self.fast_trace = snapshot["fast_trace"].copy()
        self.slow_trace = snapshot["slow_trace"].copy()
        self.W_mem = snapshot["W_mem"].copy()
        self.episodic = deque(snapshot["episodic"], maxlen=self.config.short_term_capacity)
