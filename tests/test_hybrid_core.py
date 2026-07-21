import numpy as np

from ema.hybrid import HybridCore
from ema.quantum.layer import QuantumLayerConfig


def test_hybrid_core_runs_end_to_end():
    core = HybridCore(
        seed=0,
        state_dim=10,
        repr_dim=8,
        quantum_config=QuantumLayerConfig(backend="null", n_qubits=4, seed=0),
    )
    for _ in range(10):
        out = core.choose(["A", "B"])
        assert out == 0 or out in ("A", "B")


def test_hybrid_core_reports_backend_description():
    core = HybridCore(seed=0, quantum_config=QuantumLayerConfig(backend="null", n_qubits=3, seed=0))
    desc = core.describe_quantum_backend()
    assert "null" in desc
    assert "classical-approximation" in desc


def test_zero_coupling_hybrid_close_to_classical_dynamics():
    """With quantum coupling set to zero, the state update term from the
    quantum layer should be exactly zero, so state evolution should be
    identical to a ClassicalCore built with the same seed/config."""
    from ema.classical import ClassicalCore

    seed = 123
    classical = ClassicalCore(seed=seed, state_dim=10, repr_dim=8)
    hybrid = HybridCore(
        seed=seed,
        state_dim=10,
        repr_dim=8,
        quantum_config=QuantumLayerConfig(backend="null", n_qubits=4, coupling=0.0, seed=seed),
    )

    candidates_sequence = [["A", "B", "C"] for _ in range(20)]
    for candidates in candidates_sequence:
        classical.step(candidates)
        hybrid.step(candidates)

    assert np.allclose(classical.state.vector, hybrid.state.vector, atol=1e-8)
