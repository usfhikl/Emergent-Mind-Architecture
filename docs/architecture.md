# Architecture

See the README for the top-level Mermaid diagram and mathematical
model. This document goes one level deeper into each module and lists
the full experiment catalog (Experiments 1-10 from the project brief).

## Module map

```
src/ema/
  core/          Candidate, Decision, StepRecord, BaseCognitiveCore
  representation/  CandidateEmbedder (hash-based random projection)
  state/         InternalState (leaky recurrent dynamics + arousal)
  memory/        Memory (fast/slow leaky-integrator traces + episodic buffer)
  decision/      ChoiceFormation (resonance scoring + lateral inhibition)
  quantum/       QuantumBackend, NullQuantumBackend, QiskitVariationalBackend,
                 PennyLaneVariationalBackend, QuantumLayer
  classical/     ClassicalCore (quantum_layer=None)
  hybrid/        HybridCore (quantum_layer=QuantumLayer)
  config/        EMAConfig, build_core (YAML-driven construction)
  evaluation/    metrics.py
  visualization/ plots.py
  experiments/   baselines.py, runner.py
```

## Design principle: one pipeline, no special cases

`BaseCognitiveCore.step()` is the single code path for every input
shape (N=1 accept/reject, N>1 select-or-reject). There is no branch
that says "if there's only one candidate, do X" — the Choice Formation
Layer's competitive relaxation degenerates naturally to a threshold test
when N=1. This was a deliberate constraint: two separate code paths for
the two cases described in the brief could too easily hide a hardcoded
rule in one of them.

## Full experiment catalog

Experiments 1-5 are implemented as standalone scripts in `experiments/`.
Experiments 6-10 are described here with a recommended implementation
sketch (left as documented extensions to keep the repository's runnable
core focused — see `docs/roadmap.md` Phase 6).

### Experiment 6 — Predictability by a naive observer
**Hypothesis**: a simple external predictor (e.g. "repeat the last
output", or a low-order Markov model fit to the output sequence) does
not achieve high accuracy against the cognitive core, while it may
against `StateMachineBaseline`.
**Metric**: `evaluation.metrics.predictability_by_last_output`, plus a
suggested extension fitting an order-2/3 Markov chain to
`core.history` and reporting held-out log-likelihood.
**Limitation**: "not perfectly predictable by one simple rule" is not
equivalent to "unpredictable in principle" — a sufficiently detailed
model of the code (which is fully deterministic given a seed) can
always predict it exactly. This experiment is about *simple, black-box*
predictors, not information-theoretic unpredictability.

### Experiment 7 — Persistent preference development
**Hypothesis**: `preference_persistence` (README §14) rises above the
level seen in `RandomBaseline` over a long repeated-candidate-set run.
**Setup**: 500+ steps on a fixed candidate set; compute
`preference_persistence` in sliding windows for `ClassicalCore` vs.
`RandomBaseline`.

### Experiment 8 — Collapse into one permanent preference
**Hypothesis**: for some seeds/configs, the system's selection
distribution can collapse toward near-exclusive selection of one
candidate; the arousal homeostasis mechanism (README §7) is a candidate
explanation for *why this does not happen for all configs* (it
actively raises the rejection-acceptance threshold after long accept
streaks).
**Metric**: track `choice_diversity` and rolling acceptance rate
(`visualization.plots.rolling_acceptance_rate`) over very long runs
(1000+ steps); report the fraction of configurations (across seeds)
that reach near-collapse (choice_diversity below a documented cutoff)
by the end of the run.

### Experiment 9 — Total rejection regime
**Hypothesis**: for some region of `(base_threshold,
arousal_threshold_gain)` config space, the system can enter an extended
"reject everything" regime, and the homeostatic arousal mechanism
determines whether/when it exits.
**Setup**: grid-search `base_threshold` in a small range; report
rejection_rate and the longest all-rejection run length per config.

### Experiment 10 — State complexity scaling
**Hypothesis**: increasing `state_dim` (and correspondingly `n_qubits`
for the hybrid core) produces qualitatively different behavior
(measured via the full `evaluation.metrics.summarize` vector), not just
quantitatively noisier behavior at the same statistical profile.
**Setup**: run identical experiments (e.g. Experiment 2's protocol) at
`state_dim ∈ {4, 8, 16, 32, 64}`; compare metric vectors.
**Also tests**: whether entanglement's contribution (qiskit/pennylane
vs. `null` backend, Experiment 5) grows, shrinks, or stays flat as
`n_qubits` increases — since entanglement's classical simulation cost
grows exponentially, this is also where the practical scaling limit of
the statevector-simulation approach becomes visible.
