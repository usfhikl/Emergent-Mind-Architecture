"""
Qiskit-based quantum backend.

Circuit structure (per call to `evolve_and_measure`):

  1. Encoding layer: RY(angle_i) on qubit i, where
         angle_i = classical_summary_i + input_summary_i
     This embeds a classical summary of (internal state, current
     candidate representation) as single-qubit rotations -- a standard
     "angle encoding" feature map.

  2. Entangling layer: a linear chain of CNOTs (qubit i controls i+1),
     applied once. This is what makes the circuit genuinely quantum
     (produces entangled states not reducible to a per-qubit product),
     as opposed to `NullQuantumBackend`'s product-state approximation.

  3. Variational layer: RY(theta_i) on qubit i, where theta are
     parameters owned by this backend and updated slowly after each
     decision (see `update_after_decision`) -- NOT trained against any
     external label, since none exists.

  4. Measurement: exact expectation values <Z_i> computed from the
     simulated statevector (no shot noise, so results are reproducible
     given the same parameters/inputs -- see `configs` for a shot-based
     variant if stochastic measurement is desired for a specific
     experiment).

Only Qiskit Aer / Qiskit's built-in Statevector simulator is used --
no real hardware access is attempted by default (see docs/quantum_layer.md
for how to wire in a real-hardware `Provider` if desired; this is left
as an optional, explicitly-configured extension, per project scope).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .backend import QuantumBackend


class QiskitVariationalBackend(QuantumBackend):
    name = "qiskit"
    is_true_quantum = True

    def __init__(self, n_qubits: int = 6, seed: Optional[int] = None, drift_rate: float = 0.05):
        super().__init__(n_qubits=n_qubits, seed=seed)
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-0.1, 0.1, size=n_qubits)
        self.drift_rate = drift_rate
        self._last_angles: Optional[np.ndarray] = None

    @classmethod
    def is_available(cls) -> bool:
        try:
            import qiskit  # noqa: F401
            from qiskit.quantum_info import Statevector  # noqa: F401
        except ImportError:
            return False
        return True

    def _resize(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_qubits)
        n = min(vec.shape[0], self.n_qubits)
        out[:n] = vec[:n]
        return out

    def _build_circuit(self, encoding_angles: np.ndarray):
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(self.n_qubits)
        for i, angle in enumerate(encoding_angles):
            qc.ry(float(angle), i)
        for i in range(self.n_qubits - 1):
            qc.cx(i, i + 1)
        for i, t in enumerate(self.theta):
            qc.ry(float(t), i)
        return qc

    def evolve_and_measure(self, classical_summary: np.ndarray, input_summary: np.ndarray) -> np.ndarray:
        from qiskit.quantum_info import Statevector, SparsePauliOp

        c = self._resize(np.asarray(classical_summary, dtype=float))
        x = self._resize(np.asarray(input_summary, dtype=float))
        angles = c + x
        self._last_angles = angles

        qc = self._build_circuit(angles)
        state = Statevector.from_instruction(qc)

        expectations = np.zeros(self.n_qubits)
        for i in range(self.n_qubits):
            label = ["I"] * self.n_qubits
            label[self.n_qubits - 1 - i] = "Z"  # Qiskit little-endian qubit order
            op = SparsePauliOp("".join(label))
            expectations[i] = float(np.real(state.expectation_value(op)))
        return expectations

    def update_after_decision(self, accepted: bool) -> None:
        sign = 1.0 if accepted else -1.0
        if self._last_angles is not None:
            sensitivity = np.abs(np.sin(self._last_angles + self.theta))
            self.theta += self.drift_rate * sign * sensitivity
        self.theta = np.clip(self.theta, -np.pi, np.pi)
