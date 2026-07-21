"""
BaseCognitiveCore: shared orchestration for the classical and hybrid cores.

Wires together, in order, the pipeline:

    candidates
      -> CandidateEmbedder            (Representation Layer)
      -> [QuantumLayer]                (optional; Quantum Layer)
      -> InternalState.step            (Internal State Layer, F)
      -> ChoiceFormation.decide        (Choice Formation Layer, H)
      -> Memory.record                 (Memory Layer, G)
      -> InternalState/ChoiceFormation.update_after_decision (plasticity)

This module contains no candidate-specific logic of any kind: every
input is handled by exactly this pipeline, whether it is `"cat"`,
`42`, or `["red", "green", "blue"]`.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from ema.core.types import Candidate, Decision, StepRecord
from ema.representation.embedding import CandidateEmbedder
from ema.state.internal_state import InternalState, InternalStateConfig
from ema.memory.memory import Memory, MemoryConfig
from ema.decision.choice_formation import ChoiceFormation, ChoiceFormationConfig


class BaseCognitiveCore:
    """Not intended to be instantiated directly -- use ClassicalCore or
    HybridCore, which configure `self.quantum_layer` appropriately."""

    def __init__(
        self,
        state_dim: int = 24,
        repr_dim: int = 16,
        seed: Optional[int] = None,
        state_config: Optional[InternalStateConfig] = None,
        memory_config: Optional[MemoryConfig] = None,
        decision_config: Optional[ChoiceFormationConfig] = None,
    ):
        self.state_dim = state_dim
        self.repr_dim = repr_dim
        self.seed = seed

        self.embedder = CandidateEmbedder(dim=repr_dim, salt=seed or 0)
        self.state = InternalState(
            state_config or InternalStateConfig(dim=state_dim, seed=seed)
        )
        self.memory = Memory(memory_config or MemoryConfig(dim=state_dim, seed=seed))
        self.decision_maker = ChoiceFormation(
            decision_config
            or ChoiceFormationConfig(state_dim=state_dim, repr_dim=repr_dim, seed=seed)
        )
        self.quantum_layer = None  # set by subclasses
        self._step_index = 0
        self.history: List[StepRecord] = []

    def _input_summary(self, reprs: np.ndarray) -> np.ndarray:
        """x_bar_t: mean candidate representation for this step, used to
        drive the Internal State Layer."""
        return reprs.mean(axis=0)

    def step(self, candidates: Sequence[Candidate]) -> Decision:
        if len(candidates) == 0:
            raise ValueError("At least one candidate must be provided")

        reprs = self.embedder.embed_many(candidates)
        x_bar = self._input_summary(reprs)
        memory_bias = self.memory.bias_vector()

        quantum_contribution = None
        if self.quantum_layer is not None:
            quantum_contribution = self.quantum_layer.step(self.state.vector, x_bar)

        new_state = self.state.step(x_bar, memory_bias, quantum_contribution=quantum_contribution)

        decision = self.decision_maker.decide(
            candidates=candidates,
            reprs=reprs,
            state_vector=new_state,
            arousal=self.state.arousal,
        )

        accepted = not decision.rejected
        self.state.update_after_decision(x_bar, accepted)
        self.decision_maker.update_after_decision(new_state, accepted)
        if self.quantum_layer is not None:
            self.quantum_layer.update_after_decision(accepted)

        record = StepRecord(
            step_index=self._step_index,
            input_candidates=list(candidates),
            decision=decision,
            state_snapshot=new_state.copy(),
            quantum_snapshot=(
                dict(decision.metadata) if self.quantum_layer is not None else None
            ),
        )
        self.memory.record(record, new_state)
        self.history.append(record)
        self._step_index += 1
        return decision

    def choose(self, candidates: Sequence[Candidate]):
        """Convenience wrapper returning the external-facing output
        (0/1 for a single candidate, the chosen candidate or 0 otherwise)."""
        return self.step(candidates).as_output()

    # ---- reproducibility / persistence -------------------------------

    def snapshot(self) -> dict:
        data = {
            "state": self.state.snapshot(),
            "memory": self.memory.snapshot(),
            "decision": self.decision_maker.snapshot(),
            "step_index": self._step_index,
        }
        if self.quantum_layer is not None:
            data["quantum"] = self.quantum_layer.snapshot()
        return data

    def restore(self, snapshot: dict) -> None:
        self.state.restore(snapshot["state"])
        self.memory.restore(snapshot["memory"])
        self.decision_maker.restore(snapshot["decision"])
        self._step_index = snapshot["step_index"]
        if self.quantum_layer is not None and "quantum" in snapshot:
            self.quantum_layer.restore(snapshot["quantum"])
