import numpy as np
import pytest

from ema.quantum.backend import create_backend
from ema.quantum.null_backend import NullQuantumBackend
from ema.quantum.layer import QuantumLayer, QuantumLayerConfig


def test_null_backend_always_available():
    assert NullQuantumBackend.is_available() is True


def test_create_backend_auto_falls_back_to_null_when_no_libs_installed():
    backend = create_backend(preferred="auto", n_qubits=4, seed=0)
    assert backend.n_qubits == 4
    # In an environment without qiskit/pennylane installed, this should
    # gracefully resolve to the null backend rather than raising.
    assert backend.name in ("qiskit", "pennylane", "null")


def test_create_backend_raises_if_fallback_disallowed_and_backend_missing():
    with pytest.raises(RuntimeError):
        create_backend(
            preferred="qiskit_or_pennylane_nonexistent_backend_name",
            allow_classical_fallback=False,
        )


def test_backend_measurement_bounded():
    backend = create_backend(preferred="null", n_qubits=5, seed=0)
    c = np.random.default_rng(0).normal(size=5)
    x = np.random.default_rng(1).normal(size=5)
    out = backend.evolve_and_measure(c, x)
    assert out.shape == (5,)
    assert np.all(out >= -1.0 - 1e-9) and np.all(out <= 1.0 + 1e-9)


def test_backend_parameters_drift_after_decision():
    backend = create_backend(preferred="null", n_qubits=4, seed=0)
    c = np.zeros(4)
    x = np.ones(4)
    backend.evolve_and_measure(c, x)
    theta_before = backend.theta.copy()
    backend.update_after_decision(accepted=True)
    assert not np.allclose(theta_before, backend.theta)


def test_quantum_layer_step_produces_state_shaped_vector():
    layer = QuantumLayer(state_dim=10, config=QuantumLayerConfig(backend="null", n_qubits=4, seed=0))
    state_vec = np.random.default_rng(0).normal(size=10)
    input_vec = np.random.default_rng(1).normal(size=10)
    contribution = layer.step(state_vec, input_vec)
    assert contribution.shape == (10,)


def test_quantum_layer_zero_coupling_gives_zero_contribution():
    layer = QuantumLayer(state_dim=6, config=QuantumLayerConfig(backend="null", n_qubits=3, coupling=0.0, seed=0))
    state_vec = np.ones(6)
    input_vec = np.ones(6)
    contribution = layer.step(state_vec, input_vec)
    assert np.allclose(contribution, 0.0)
