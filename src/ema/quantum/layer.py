"""
QuantumLayer: orchestrates a QuantumBackend within the hybrid architecture.

Implements the classical <-> quantum interface described in the README's
mathematical model:

    |psi_(t+1)> = Q(|psi_t>, encoded_input, classical_state)

Here |psi_t> is implicit in each backend's internal variational
parameters (`theta`), which persist across calls (analogous to the
quantum state's parametric memory) -- we do not attempt to carry an
explicit statevector across calls (that would require either exponential
classical memory or genuine hardware persistence, neither of which is
appropriate for this project's scope). What DOES persist, and is exactly
what makes this a `Q(...)` evolution rather than a stateless feature map,
is `theta`, whose drift depends on the system's own past decisions.

`encode` reduces the (potentially high-dimensional) classical state and
candidate representation to `n_qubits`-length vectors via a fixed random
projection (kept small deliberately -- see docs/quantum_layer.md for a
discussion of why we do not attempt amplitude encoding of the full state,
which would require O(2^n) classical parameters to even describe and
defeats the purpose of using a small circuit).

The `coupling` config controls how strongly the measured expectation
values influence the classical state update -- setting `coupling=0`
exactly recovers the classical-only baseline (`ClassicalCore`), which is
what Experiment 5 uses to establish a controlled comparison.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .backend import QuantumBackend, create_backend


@dataclass
class QuantumLayerConfig:
    backend: str = "auto"
    n_qubits: int = 6
    coupling: float = 0.5
    seed: Optional[int] = None
    allow_classical_fallback: bool = True


class QuantumLayer:
    def __init__(self, state_dim: int, config: QuantumLayerConfig = QuantumLayerConfig()):
        self.config = config
        self.state_dim = state_dim
        self.rng = np.random.default_rng(config.seed)
        self.backend: QuantumBackend = create_backend(
            preferred=config.backend,
            n_qubits=config.n_qubits,
            seed=config.seed,
            allow_classical_fallback=config.allow_classical_fallback,
        )
        # Fixed random projections: state space -> qubit encoding space,
        # and qubit measurement space -> state space (for feeding the
        # result back into InternalState.step).
        self.W_encode_state = self.rng.normal(scale=0.5, size=(config.n_qubits, state_dim))
        self.W_encode_input = self.rng.normal(scale=0.5, size=(config.n_qubits, state_dim))
        self.W_decode = self.rng.normal(scale=1.0 / np.sqrt(config.n_qubits), size=(state_dim, config.n_qubits))

    def step(self, state_vector: np.ndarray, input_vector: np.ndarray) -> np.ndarray:
        """Run one quantum evolution + measurement, return the
        state-space contribution vector (already scaled by `coupling`)."""
        s = self._resize(state_vector, self.state_dim)
        x = self._resize(input_vector, self.state_dim)
        classical_summary = self.W_encode_state @ s
        input_summary = self.W_encode_input @ x
        expectations = self.backend.evolve_and_measure(classical_summary, input_summary)
        contribution = self.W_decode @ expectations
        return self.config.coupling * contribution

    def update_after_decision(self, accepted: bool) -> None:
        self.backend.update_after_decision(accepted)

    @staticmethod
    def _resize(vec: np.ndarray, dim: int) -> np.ndarray:
        if vec.shape[0] == dim:
            return vec
        out = np.zeros(dim)
        n = min(vec.shape[0], dim)
        out[:n] = vec[:n]
        return out

    def describe(self) -> str:
        return self.backend.describe()

    def snapshot(self) -> dict:
        return {"backend_theta": self.backend.snapshot_params()}

    def restore(self, snapshot: dict) -> None:
        self.backend.restore_params(snapshot["backend_theta"])
