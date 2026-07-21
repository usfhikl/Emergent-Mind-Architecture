"""Emergent Mind Architecture (EMA): a minimal hybrid quantum-classical
computational system for studying emergent autonomous choice.

See README.md for the full scientific description, mathematical model,
and usage examples. This package intentionally exposes a small, stable
public API:

    from ema.classical import ClassicalCore
    from ema.hybrid import HybridCore

Both cores share the same `.step(candidates) -> Decision` and
`.choose(candidates) -> output` interface.
"""

__version__ = "0.1.0"
