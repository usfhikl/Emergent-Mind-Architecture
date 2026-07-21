"""
Quantum Backend abstraction.

Defines the interface every quantum backend must implement, plus a
factory that selects a concrete backend with graceful fallback:

    requested backend unavailable
        -> try other installed quantum backends
        -> fall back to the classical NullBackend approximation
           (only if explicitly permitted by config)

What the quantum layer does and does NOT do
---------------------------------------------
DOES:
  - Encode a summary of the current classical state + candidate input
    as rotation angles on a small register of qubits.
  - Apply an entangling variational circuit whose parameters slowly
    drift based on past decision outcomes (a quantum analogue of the
    classical Hebbian update in `InternalState`).
  - Measure Pauli-Z expectation values on each qubit and return them as
    a real vector, which is added into the classical state update as
    one more additive term (see `InternalState.step`).

DOES NOT:
  - Use quantum measurement as the decision mechanism itself. Measurement
    outcomes are one input among several (recurrent state, memory bias,
    input drive); the decision threshold and competition dynamics live
    entirely in `decision/choice_formation.py` and operate on the
    resulting classical state.
  - Claim any interpretive or consciousness-related significance for
    superposition or entanglement. They are used here strictly as a
    non-linear, high-dimensional feature transform with a genuinely
    different mathematical structure (unitary evolution + projective
    measurement) than the classical recurrent map, so that Experiment 5
    (classical vs. quantum vs. hybrid) has something structurally
    different to compare against.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

logger = logging.getLogger("ema.quantum")


class QuantumBackend(ABC):
    """Common interface for all quantum (or quantum-approximating) backends."""

    name: str = "abstract"
    is_true_quantum: bool = False  # False for classical approximations

    def __init__(self, n_qubits: int, seed: Optional[int] = None):
        self.n_qubits = n_qubits
        self.seed = seed

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Whether the required libraries are importable in this environment."""

    @abstractmethod
    def evolve_and_measure(
        self, classical_summary: np.ndarray, input_summary: np.ndarray
    ) -> np.ndarray:
        """Encode classical_summary + input_summary, evolve, measure.

        Returns a real-valued vector of length `n_qubits` (Pauli-Z
        expectation values, or the classical-approximation analogue),
        each component in [-1, 1].
        """

    @abstractmethod
    def update_after_decision(self, accepted: bool) -> None:
        """Drift the variational parameters based on the outcome of the
        decision the system itself made (see module docstring)."""

    def describe(self) -> str:
        kind = "true-quantum-simulation" if self.is_true_quantum else "classical-approximation"
        return f"{self.name} ({kind}, n_qubits={self.n_qubits})"

    def snapshot_params(self) -> np.ndarray:
        """Return the backend's mutable variational parameters (`theta`)
        for serialization. All concrete backends in this project expose
        a `theta` attribute with this meaning."""
        return self.theta.copy()

    def restore_params(self, theta: np.ndarray) -> None:
        self.theta = theta.copy()


def _import_qiskit_backend():
    from .qiskit_backend import QiskitVariationalBackend

    return QiskitVariationalBackend


def _import_pennylane_backend():
    from .pennylane_backend import PennyLaneVariationalBackend

    return PennyLaneVariationalBackend


def _import_null_backend():
    from .null_backend import NullQuantumBackend

    return NullQuantumBackend


BACKEND_REGISTRY = {
    "qiskit": _import_qiskit_backend,
    "pennylane": _import_pennylane_backend,
    "null": _import_null_backend,
}


def create_backend(
    preferred: str = "auto",
    n_qubits: int = 6,
    seed: Optional[int] = None,
    allow_classical_fallback: bool = True,
) -> QuantumBackend:
    """Instantiate the best available quantum backend.

    Parameters
    ----------
    preferred:
        "auto" | "qiskit" | "pennylane" | "null".
        "auto" tries qiskit, then pennylane, then falls back to "null"
        (a classical approximation) if `allow_classical_fallback`.
    """
    order = ["qiskit", "pennylane"] if preferred == "auto" else [preferred]

    for name in order:
        loader = BACKEND_REGISTRY.get(name)
        if loader is None:
            continue
        try:
            cls = loader()
        except ImportError:
            logger.info("Quantum backend '%s' not installed; skipping.", name)
            continue
        if cls.is_available():
            logger.info("Using quantum backend: %s", name)
            return cls(n_qubits=n_qubits, seed=seed)
        logger.info("Quantum backend '%s' importable but reports unavailable.", name)

    if preferred != "null" and not allow_classical_fallback:
        raise RuntimeError(
            f"No quantum backend available for preference='{preferred}' and "
            "allow_classical_fallback=False."
        )

    logger.warning(
        "No real quantum backend available (or none requested); falling back to "
        "the classical NullBackend approximation. This mode does NOT use "
        "actual quantum computation -- see quantum/null_backend.py."
    )
    cls = _import_null_backend()
    return cls(n_qubits=n_qubits, seed=seed)
