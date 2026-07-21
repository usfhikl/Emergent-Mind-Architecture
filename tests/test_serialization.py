import numpy as np
import pytest

from ema.classical import ClassicalCore
from ema.hybrid import HybridCore
from ema.quantum.layer import QuantumLayerConfig
from ema.quantum.backend import create_backend


def test_hybrid_snapshot_includes_quantum_params():
    core = HybridCore(
        seed=0, state_dim=8, repr_dim=6,
        quantum_config=QuantumLayerConfig(backend="null", n_qubits=4, seed=0),
    )
    core.step(["A", "B"])
    snap = core.snapshot()
    assert "quantum" in snap
    assert "backend_theta" in snap["quantum"]


def test_hybrid_quantum_params_roundtrip():
    core = HybridCore(
        seed=1, state_dim=8, repr_dim=6,
        quantum_config=QuantumLayerConfig(backend="null", n_qubits=4, seed=1),
    )
    core.step(["A", "B"])
    core.step(["A"])
    snap = core.snapshot()
    theta_before = core.quantum_layer.backend.theta.copy()

    core.step(["B", "A"])
    assert not np.allclose(theta_before, core.quantum_layer.backend.theta)

    core.restore(snap)
    assert np.allclose(theta_before, core.quantum_layer.backend.theta)


def test_classical_core_snapshot_has_no_quantum_key():
    core = ClassicalCore(seed=0)
    core.step(["A"])
    snap = core.snapshot()
    assert "quantum" not in snap


def test_invalid_input_empty_candidates():
    core = ClassicalCore(seed=0)
    with pytest.raises(ValueError):
        core.step([])


def test_invalid_dim_raises():
    from ema.representation.embedding import CandidateEmbedder

    with pytest.raises(ValueError):
        CandidateEmbedder(dim=0)


def test_backend_fallback_missing_library_does_not_crash():
    """Requesting an unavailable named backend with fallback allowed
    should silently resolve to the null backend rather than raising."""
    backend = create_backend(preferred="qiskit", n_qubits=3, seed=0, allow_classical_fallback=True)
    assert backend.name in ("qiskit", "null")


def test_backend_fallback_disallowed_raises_clear_error():
    with pytest.raises(RuntimeError) as excinfo:
        create_backend(preferred="totally_bogus_backend", allow_classical_fallback=False)
    assert "No quantum backend available" in str(excinfo.value)


def test_config_validation_rejects_bad_mode():
    from ema.config.config import EMAConfig

    cfg = EMAConfig(mode="not_a_real_mode")
    with pytest.raises(ValueError):
        cfg.validate()


def test_config_builds_working_core():
    from ema.config.config import EMAConfig, build_core

    cfg = EMAConfig(mode="classical", seed=0, state_dim=8, repr_dim=6)
    core = build_core(cfg)
    out = core.choose(["A", "B"])
    assert out == 0 or out in ("A", "B")
