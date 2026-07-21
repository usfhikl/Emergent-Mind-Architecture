# Limitations

This document consolidates limitations mentioned throughout the README
and other docs, for a single reference point.

## Scientific / interpretive limitations

- No claim of consciousness, sentience, subjective experience, free
  will, or moral status is made or implied by any part of this project.
  "Emergent autonomous choice" refers strictly to a decision function
  that is the product of an evolving dynamical system rather than a
  closed-form rule — see `docs/theory.md`.
- "Preference" and "arousal" are engineering names for specific
  mathematical quantities (a resonance-matrix bias and a homeostatic
  scalar respectively), not claims about affective or motivational
  states.
- Results are specific to the metrics and experiment designs in this
  repository. They should not be generalized beyond what a given
  experiment script actually measures.

## Architectural limitations

- Small state/representation dimensionality by design; behavior at
  much larger scales is only partially explored (Experiment 10).
- The candidate embedding carries no semantic content — candidates are
  effectively opaque tokens to the system, differentiated only by their
  (fixed, stable) random-projection coordinates.
- `history_dependence` and perturbation-sensitivity results are
  black-box behavioral probes, not a formal dynamical-systems (Lyapunov
  exponent, bifurcation analysis) characterization.

## Quantum-layer limitations

- Exact statevector simulation is used, which scales as `O(2^m)` in
  qubit count `m` — this bounds how large `n_qubits` can practically
  be set.
- The persistent "quantum state" across steps is only the variational
  parameter vector `theta`, not a genuinely persistent statevector; each
  step re-prepares the circuit. This is an explicit information
  bottleneck (see `docs/quantum_layer.md`).
- The classical fallback (`NullQuantumBackend`) omits entanglement; any
  result obtained without qiskit/pennylane installed should be reported
  as using the classical approximation, and the code logs a warning
  whenever this fallback occurs so it is never silent.
- No real-hardware backend is wired in by default (see
  `docs/quantum_layer.md`'s "Real hardware" section for the extension
  point and its consequences for reproducibility).

## Engineering limitations

- Single-process, in-memory execution; no distributed or persistent
  storage layer is provided (episodic memory is bounded by
  `MemoryConfig.short_term_capacity` and kept in RAM).
- `CandidateEmbedder`'s canonicalization of exotic Python objects
  (arbitrary classes without a stable `__repr__`) falls back to
  `repr()`, which is not guaranteed stable across processes for such
  objects — stick to strings, numbers, lists/tuples, and dicts of these
  for guaranteed reproducibility.
