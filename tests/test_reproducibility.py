import numpy as np

from ema.classical import ClassicalCore
from ema.hybrid import HybridCore
from ema.quantum.layer import QuantumLayerConfig


def test_same_seed_same_config_reproducible_classical():
    seq = [["A", "B", "C"], ["A"], ["B", "C"], ["A", "B", "C", "D"]] * 5

    core1 = ClassicalCore(seed=99, state_dim=10, repr_dim=8)
    core2 = ClassicalCore(seed=99, state_dim=10, repr_dim=8)

    outputs1 = [core1.choose(c) for c in seq]
    outputs2 = [core2.choose(c) for c in seq]

    assert outputs1 == outputs2
    assert np.allclose(core1.state.vector, core2.state.vector)


def test_same_seed_same_config_reproducible_hybrid_null_backend():
    """The null backend is fully deterministic (no shot noise), so the
    hybrid core should also be exactly reproducible given a fixed seed."""
    seq = [["X", "Y"], ["X"], ["Y", "Z"]] * 5

    qcfg = QuantumLayerConfig(backend="null", n_qubits=4, coupling=0.4, seed=7)
    core1 = HybridCore(seed=7, state_dim=8, repr_dim=6, quantum_config=qcfg)

    qcfg2 = QuantumLayerConfig(backend="null", n_qubits=4, coupling=0.4, seed=7)
    core2 = HybridCore(seed=7, state_dim=8, repr_dim=6, quantum_config=qcfg2)

    outputs1 = [core1.choose(c) for c in seq]
    outputs2 = [core2.choose(c) for c in seq]

    assert outputs1 == outputs2
    assert np.allclose(core1.state.vector, core2.state.vector)


def test_different_seed_generally_diverges():
    seq = [["A", "B", "C"]] * 30
    core1 = ClassicalCore(seed=1, state_dim=10, repr_dim=8)
    core2 = ClassicalCore(seed=2, state_dim=10, repr_dim=8)
    outputs1 = [core1.choose(c) for c in seq]
    outputs2 = [core2.choose(c) for c in seq]
    assert outputs1 != outputs2


def test_saved_state_restore_reproduces_future_trajectory():
    """Same input from a saved internal state (deterministic backend)
    should reproduce the same decision, even on a fresh core object."""
    core = ClassicalCore(seed=5, state_dim=10, repr_dim=8)
    for c in [["A", "B"], ["A"], ["B", "C"]]:
        core.step(c)
    snapshot = core.snapshot()

    next_input = ["A", "B", "C"]
    core.step(next_input)
    expected_vector = core.state.vector.copy()

    fresh = ClassicalCore(seed=5, state_dim=10, repr_dim=8)
    fresh.restore(snapshot)
    fresh.step(next_input)

    assert np.allclose(fresh.state.vector, expected_vector)
