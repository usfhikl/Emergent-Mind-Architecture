# Roadmap

## Phase 1 — Minimal classical core *(implemented)*
`CandidateEmbedder`, `InternalState`, `ChoiceFormation`,
`ClassicalCore`. Deterministic given a seed; no memory or plasticity.

## Phase 2 — Dynamic internal state *(implemented)*
Leaky recurrent dynamics (`InternalState.step`), arousal homeostasis,
Hebbian plasticity of `W_in` and the resonance matrix `R`.

## Phase 3 — Memory and history dependence *(implemented)*
`Memory` (fast/slow leaky-integrator traces + episodic buffer),
`Experiment 3` (history dependence), `Experiment 4` (state
perturbation).

## Phase 4 — Quantum simulator integration *(implemented)*
`QuantumBackend` abstraction, `QiskitVariationalBackend`,
`PennyLaneVariationalBackend`, `NullQuantumBackend` fallback.

## Phase 5 — Hybrid quantum-classical dynamics *(implemented)*
`QuantumLayer`, `HybridCore`, coupling-strength experiments
(`Experiment 5`).

## Phase 6 — Benchmarking *(partially implemented)*
Experiments 1-5 implemented as runnable scripts with JSON output.
Experiments 6-10 are specified in `docs/architecture.md` with
implementation sketches; contributions implementing them as standalone
scripts in `experiments/` are welcome (see `CONTRIBUTING.md`).

## Phase 7 — Real quantum hardware experiments *(not implemented; documented extension point)*
`docs/quantum_layer.md` describes exactly what would need to change in
`QiskitVariationalBackend` to target real IBM Quantum hardware via a
`Sampler`/`Estimator` primitive, and the reproducibility consequences
(shot noise) that would follow. This is intentionally left as future
work rather than implemented against a live account/credentials, per
the project's CPU-only, dependency-light design goal.

## Beyond Phase 7 (ideas, not commitments)

- A formal dynamical-systems characterization of the internal state's
  attractor structure (fixed points, limit cycles) as a complement to
  the current black-box behavioral metrics.
- A second candidate-representation strategy (e.g. a small learned
  autoencoder) to compare against the current hash-based random
  projection, to check whether representation structure (vs. pure
  identity) changes any of Experiments 1-10's conclusions.
- Shot-based (sampled, non-exact) measurement mode for the quantum
  backends, as an explicitly-labeled additional source of stochasticity
  distinct from the deterministic dynamics (see the module docstring of
  `src/ema/quantum/backend.py`, "IMPORTANT DESIGN PRINCIPLE" in the
  original project brief).
