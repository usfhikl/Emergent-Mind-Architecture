"""
PennyLane-based quantum backend.

Same circuit structure and scientific role as `QiskitVariationalBackend`
(see that module's docstring), implemented against PennyLane's
`default.qubit` simulator instead of Qiskit. Provided as a second,
independent implementation of the same variational circuit so that
Experiment 5 can also check backend-to-backend agreement as a basic
correctness sanity check (two independent quantum SDKs simulating the
same circuit should produce numerically equivalent expectation values).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .backend import QuantumBackend


class PennyLaneVariationalBackend(QuantumBackend):
    name = "pennylane"
    is_true_quantum = True

    def __init__(self, n_qubits: int = 6, seed: Optional[int] = None, drift_rate: float = 0.05):
        super().__init__(n_qubits=n_qubits, seed=seed)
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-0.1, 0.1, size=n_qubits)
        self.drift_rate = drift_rate
        self._last_angles: Optional[np.ndarray] = None
        self._qnode = None

    @classmethod
    def is_available(cls) -> bool:
        try:
            import pennylane  # noqa: F401
        except ImportError:
            return False
        return True

    def _resize(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_qubits)
        n = min(vec.shape[0], self.n_qubits)
        out[:n] = vec[:n]
        return out

    def _get_qnode(self):
        if self._qnode is not None:
            return self._qnode

        import pennylane as qml

        dev = qml.device("default.qubit", wires=self.n_qubits)

        @qml.qnode(dev)
        def circuit(encoding_angles, theta):
            for i in range(self.n_qubits):
                qml.RY(encoding_angles[i], wires=i)
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            for i in range(self.n_qubits):
                qml.RY(theta[i], wires=i)
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        self._qnode = circuit
        return circuit

    def evolve_and_measure(self, classical_summary: np.ndarray, input_summary: np.ndarray) -> np.ndarray:
        c = self._resize(np.asarray(classical_summary, dtype=float))
        x = self._resize(np.asarray(input_summary, dtype=float))
        angles = c + x
        self._last_angles = angles

        circuit = self._get_qnode()
        result = circuit(angles, self.theta)
        return np.array([float(r) for r in result])

    def update_after_decision(self, accepted: bool) -> None:
        sign = 1.0 if accepted else -1.0
        if self._last_angles is not None:
            sensitivity = np.abs(np.sin(self._last_angles + self.theta))
            self.theta += self.drift_rate * sign * sensitivity
        self.theta = np.clip(self.theta, -np.pi, np.pi)
