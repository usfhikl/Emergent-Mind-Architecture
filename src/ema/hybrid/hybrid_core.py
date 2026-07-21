"""
HybridCore: the quantum-classical cognitive core.

Adds a `QuantumLayer` whose measured output enters the Internal State
Layer's update as one additive term (see `InternalState.step` and
`BaseCognitiveCore.step`). Everything downstream of the state update
(choice formation, memory) is unchanged classical code shared with
`ClassicalCore` -- the quantum layer's *only* channel of influence on
the final decision is through that single additive contribution to
S_(t+1), and through its own parameter drift after each decision.

Setting `quantum_config.coupling = 0.0` makes HybridCore numerically
degenerate with ClassicalCore for the state update (though the quantum
backend still runs and its `theta` drifts -- to fully disable quantum
computation, use `ClassicalCore` directly, which never instantiates a
backend at all).
"""

from __future__ import annotations

from typing import Optional

from ema.core.base_core import BaseCognitiveCore
from ema.quantum.layer import QuantumLayer, QuantumLayerConfig


class HybridCore(BaseCognitiveCore):
    def __init__(self, *args, quantum_config: Optional[QuantumLayerConfig] = None, **kwargs):
        super().__init__(*args, **kwargs)
        qcfg = quantum_config or QuantumLayerConfig(seed=self.seed)
        self.quantum_layer = QuantumLayer(state_dim=self.state_dim, config=qcfg)

    def describe_quantum_backend(self) -> str:
        return self.quantum_layer.describe()
