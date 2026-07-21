"""
NullQuantumBackend: classical approximation, used only as a fallback.

This backend performs NO quantum computation. It exists so that:
  (a) the rest of the system can run on any machine with no quantum
      libraries installed, and
  (b) Experiment 9/10 in the experiments suite can explicitly compare
      "quantum layer disabled/approximated" against real quantum
      backends, to see whether genuine quantum evolution changes
      behavior relative to this structurally-similar classical stand-in.

What it approximates
---------------------
For each qubit i, the Qiskit/PennyLane backends apply an RY(angle_i)
rotation (from |0>) followed by an entangling layer and a further
parameterized rotation, then measure <Z_i>. This backend reproduces only
the *single-qubit, non-entangled* part of that computation:

    angle_i = classical_summary_i + input_summary_i + theta_i
    <Z_i>_approx = cos(angle_i)

This is mathematically exactly the expectation value <Z> of a single
qubit rotated by RY(angle) starting from |0>, with NO entanglement term.
It is therefore a genuine (if restricted) special case of the quantum
computation, not an arbitrary stand-in -- but it deliberately omits
entanglement, which is exactly the structural difference Experiment 5
and 10 are designed to probe (does entanglement / genuine multi-qubit
correlation change system behavior relative to this product-state
approximation?).

theta drifts via the same sign-based update rule as the real quantum
backends' variational parameters (see `update_after_decision`).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .backend import QuantumBackend


class NullQuantumBackend(QuantumBackend):
    name = "null"
    is_true_quantum = False

    def __init__(self, n_qubits: int = 6, seed: Optional[int] = None, drift_rate: float = 0.05):
        super().__init__(n_qubits=n_qubits, seed=seed)
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-0.1, 0.1, size=n_qubits)
        self.drift_rate = drift_rate
        self._last_angles: Optional[np.ndarray] = None

    @classmethod
    def is_available(cls) -> bool:
        return True  # numpy-only; always available

    def _resize(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n_qubits)
        n = min(vec.shape[0], self.n_qubits)
        out[:n] = vec[:n]
        return out

    def evolve_and_measure(self, classical_summary: np.ndarray, input_summary: np.ndarray) -> np.ndarray:
        c = self._resize(np.asarray(classical_summary, dtype=float))
        x = self._resize(np.asarray(input_summary, dtype=float))
        angles = c + x + self.theta
        self._last_angles = angles
        return np.cos(angles)

    def update_after_decision(self, accepted: bool) -> None:
        sign = 1.0 if accepted else -1.0
        if self._last_angles is not None:
            # Nudge theta so the qubits that were most "decisive"
            # (largest |sin(angle)|, i.e. most sensitive to change)
            # drift most, mirroring a parameter-shift-style update
            # without computing an actual gradient of a cost function
            # (there is none -- there is no externally supplied label).
            sensitivity = np.abs(np.sin(self._last_angles))
            self.theta += self.drift_rate * sign * sensitivity
        self.theta = np.clip(self.theta, -np.pi, np.pi)
