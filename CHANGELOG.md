# Changelog

All notable changes to this project are documented here.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/).

## [0.1.0] - 2026-07-21

### Added
- Initial release: Representation, Internal State, Memory, Choice
  Formation, Quantum, Classical, and Hybrid layers.
- `ClassicalCore` and `HybridCore` with a shared pipeline
  (`BaseCognitiveCore`).
- `QuantumBackend` abstraction with `QiskitVariationalBackend`,
  `PennyLaneVariationalBackend`, and a classical `NullQuantumBackend`
  fallback with graceful auto-detection.
- Evaluation metrics, visualization helpers, YAML-driven configuration
  (`EMAConfig` / `build_core`).
- Baselines: `DeterministicRuleBaseline`, `RandomBaseline`,
  `StateMachineBaseline`, `BanditBaseline`.
- Experiments 1-5 as standalone, reproducible scripts with JSON/figure
  output; Experiments 6-10 documented with implementation sketches in
  `docs/architecture.md`.
- Full test suite (42 tests) covering state evolution, memory,
  decision formation, quantum backend behavior/fallback, classical and
  hybrid core pipelines, reproducibility, and serialization.
- README, architecture/theory/quantum-layer/limitations/roadmap docs.
