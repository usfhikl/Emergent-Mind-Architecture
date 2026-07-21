"""
ClassicalCore: the purely classical cognitive core.

Identical pipeline to HybridCore except `quantum_layer` is None, so the
Internal State Layer receives no quantum contribution term. This is the
principal scientific control condition: any behavioral difference
observed between ClassicalCore and HybridCore (Experiment 5) must be
attributable to the quantum evolution + measurement step, since every
other component (embedding, state dynamics, memory, decision formation)
is shared code, not a re-implementation.
"""

from __future__ import annotations

from ema.core.base_core import BaseCognitiveCore


class ClassicalCore(BaseCognitiveCore):
    """Classical baseline cognitive core (quantum layer disabled)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.quantum_layer = None
