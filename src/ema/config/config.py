"""
Unified configuration for building a ClassicalCore or HybridCore from a
single config object (or a YAML file), with basic validation.

This module exists so experiments and the CLI have one place to
construct a fully-specified, reproducible core: same seed + same config
=> same initial R/W_rec/W_in matrices => (with quantum backend set to a
deterministic simulator, no shot noise) fully reproducible trajectories,
which the reproducibility tests in `tests/test_reproducibility.py` rely
on.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional
import logging

import yaml

from ema.state.internal_state import InternalStateConfig
from ema.memory.memory import MemoryConfig
from ema.decision.choice_formation import ChoiceFormationConfig
from ema.quantum.layer import QuantumLayerConfig

logger = logging.getLogger("ema.config")


@dataclass
class EMAConfig:
    state_dim: int = 24
    repr_dim: int = 16
    seed: Optional[int] = 42

    mode: str = "classical"  # "classical" | "hybrid"

    leak: float = 0.35
    spectral_radius: float = 0.9
    input_scale: float = 1.0
    arousal_rate: float = 0.05
    hebbian_rate_state: float = 0.01

    memory_capacity: int = 500
    gamma_fast: float = 0.15
    gamma_slow: float = 0.02

    inhibition_strength: float = 0.6
    relaxation_steps: int = 12
    base_threshold: float = 0.15
    arousal_threshold_gain: float = 0.25
    hebbian_rate_decision: float = 0.01

    quantum_backend: str = "auto"
    n_qubits: int = 6
    quantum_coupling: float = 0.5
    allow_classical_fallback: bool = True

    def validate(self) -> None:
        errors = []
        if self.state_dim <= 0:
            errors.append("state_dim must be > 0")
        if self.repr_dim <= 0:
            errors.append("repr_dim must be > 0")
        if self.mode not in ("classical", "hybrid"):
            errors.append(f"mode must be 'classical' or 'hybrid', got {self.mode!r}")
        if not (0.0 < self.leak <= 1.0):
            errors.append("leak must be in (0, 1]")
        if self.spectral_radius <= 0:
            errors.append("spectral_radius must be > 0")
        if self.n_qubits <= 0:
            errors.append("n_qubits must be > 0")
        if self.quantum_backend not in ("auto", "qiskit", "pennylane", "null"):
            errors.append(f"unknown quantum_backend {self.quantum_backend!r}")
        if not self.allow_classical_fallback and self.mode == "hybrid" and self.quantum_backend == "null":
            errors.append("quantum_backend='null' with allow_classical_fallback=False is contradictory")
        if errors:
            raise ValueError("Invalid EMAConfig:\n  " + "\n  ".join(errors))

    def state_config(self) -> InternalStateConfig:
        return InternalStateConfig(
            dim=self.state_dim,
            leak=self.leak,
            spectral_radius=self.spectral_radius,
            input_scale=self.input_scale,
            arousal_rate=self.arousal_rate,
            hebbian_rate=self.hebbian_rate_state,
            seed=self.seed,
        )

    def memory_config(self) -> MemoryConfig:
        return MemoryConfig(
            dim=self.state_dim,
            short_term_capacity=self.memory_capacity,
            gamma_fast=self.gamma_fast,
            gamma_slow=self.gamma_slow,
            seed=self.seed,
        )

    def decision_config(self) -> ChoiceFormationConfig:
        return ChoiceFormationConfig(
            state_dim=self.state_dim,
            repr_dim=self.repr_dim,
            inhibition_strength=self.inhibition_strength,
            relaxation_steps=self.relaxation_steps,
            base_threshold=self.base_threshold,
            arousal_threshold_gain=self.arousal_threshold_gain,
            hebbian_rate=self.hebbian_rate_decision,
            seed=self.seed,
        )

    def quantum_config(self) -> QuantumLayerConfig:
        return QuantumLayerConfig(
            backend=self.quantum_backend,
            n_qubits=self.n_qubits,
            coupling=self.quantum_coupling,
            seed=self.seed,
            allow_classical_fallback=self.allow_classical_fallback,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "EMAConfig":
        known = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in known}
        unknown = set(data) - known
        if unknown:
            logger.warning("Ignoring unknown config keys: %s", sorted(unknown))
        return cls(**filtered)

    @classmethod
    def from_yaml(cls, path: str) -> "EMAConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f) or {}
        cfg = cls.from_dict(data)
        cfg.validate()
        return cfg

    def to_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)


def build_core(config: EMAConfig):
    """Construct a ClassicalCore or HybridCore from an EMAConfig."""
    config.validate()
    if config.mode == "classical":
        from ema.classical.classical_core import ClassicalCore

        return ClassicalCore(
            state_dim=config.state_dim,
            repr_dim=config.repr_dim,
            seed=config.seed,
            state_config=config.state_config(),
            memory_config=config.memory_config(),
            decision_config=config.decision_config(),
        )
    else:
        from ema.hybrid.hybrid_core import HybridCore

        return HybridCore(
            state_dim=config.state_dim,
            repr_dim=config.repr_dim,
            seed=config.seed,
            state_config=config.state_config(),
            memory_config=config.memory_config(),
            decision_config=config.decision_config(),
            quantum_config=config.quantum_config(),
        )
