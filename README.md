# Emergent Mind Architecture

**A Minimal Hybrid Quantum-Classical Computational System for Emergent Autonomous Choice**

[![Tests](https://img.shields.io/badge/tests-42%20passing-brightgreen)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)]()

---

## 1. Short explanation

Emergent Mind Architecture (EMA) is a small, interpretable, hybrid
quantum-classical computational system that takes one or more candidate
values and either **accepts/rejects** a single candidate or **selects
exactly one candidate (or rejects all of them)** from a set. The
decision is never computed by an explicit rule the developer wrote down.
Instead it emerges from the interaction of a recurrent internal state, a
memory trace, a competitive choice-formation dynamic, and (optionally) a
small variational quantum circuit — all of which evolve as a function of
the system's own history.

```python
from ema.classical import ClassicalCore

core = ClassicalCore(seed=42)
core.choose(["apple"])                 # -> 0 or 1
core.choose(["apple", "banana", "kiwi"])  # -> "apple" | "banana" | "kiwi" | 0
```

## 2. Motivation

Most "choice" in software is either a hardcoded rule (`argmax`, a
priority list) or a random draw. Neither is scientifically interesting
as a model of *self-directed* computational behavior. This project asks
a narrower, answerable question: **can a small dynamical system, with no
externally supplied reward signal or preference table, develop
consistent-but-revisable choice patterns purely from the interaction of
its own state, memory, and plasticity?** And separately: **does adding a
genuinely quantum evolution/measurement step to that system change its
behavior in a measurable way?**

## 3. What this project is

- A modular, inspectable **dynamical system** whose state evolves
  according to explicit, documented update equations.
- A **research testbed**: baselines, metrics, and ten numbered
  experiments designed to characterize (not assert) the system's
  behavior.
- A genuine (if small) **hybrid quantum-classical architecture**, with a
  real variational quantum circuit (Qiskit and PennyLane
  implementations) that is entangling and whose parameters drift based
  on the system's own decisions — with an honest, clearly-labeled
  classical fallback (`NullQuantumBackend`) when no quantum library is
  installed.
- **Scientifically honest**: every claim in this README is either a
  precise mathematical statement about the code, or an empirical
  observation from the experiments in `experiments/`, reproducible by
  running them.

## 4. What this project is NOT

- **Not a claim of consciousness, sentience, subjective experience, or
  free will.** The system has no model of itself as an experiencing
  subject. "Emergent autonomous choice" in this project means
  *"a decision function whose output is not a closed-form function the
  developer wrote, but the product of an evolving dynamical system"* —
  nothing more.
- **Not a chatbot or language model.** It does not process natural
  language semantics; candidates are embedded via a content-addressed
  random projection with no notion of meaning (see §8).
- **Not a claim that quantum mechanics is necessary for, or explains,
  cognition or consciousness.** The quantum layer is used as a
  structurally different (entangling, unitary + measurement)
  computational primitive for comparison against the classical
  dynamics — nothing about the physics of qubits is claimed to be
  relevant to any philosophical theory of mind.
- **Not a reinforcement learner in the usual sense.** There is no
  externally supplied reward or label. The "self-reward" used by the
  plasticity rules is simply the sign of the system's own decision —
  this is a homeostatic/Hebbian mechanism, not policy optimization
  against a task objective.
- **Not a random choice generator**, and not equivalent to one — see
  Experiment 6 and the `RandomBaseline` comparisons in `experiments/`.

## 5. Scientific hypothesis

> A small, plastic, recurrent dynamical system with (a) input-driven
> and self-driven state evolution, (b) a decaying memory trace of its
> own past outcomes, and (c) competitive (not arithmetic-comparison)
> choice formation, will exhibit **path-dependent, state-sensitive,
> non-trivially-predictable decision behavior** that is qualitatively
> distinguishable from deterministic-rule and random baselines — and
> that coupling a genuinely quantum (entangling, unitary + measurement)
> evolution into the state update **measurably changes** this behavior
> relative to the classical-only configuration.

This is a hypothesis about *dynamics*, not about phenomenology. It is
falsifiable: Experiments 1–10 are designed so that "no effect" /
"indistinguishable from baseline" is a valid, reportable outcome.

## 6. Architecture

```mermaid
flowchart TD
    subgraph Input
        X[Candidates X_t]
    end

    subgraph Representation
        R[CandidateEmbedder<br/>hash-based random projection]
    end

    subgraph Quantum["Quantum Layer (optional)"]
        QE[Encode: classical summary -> RY angles]
        QC[Entangling variational circuit]
        QM[Measure: Pauli-Z expectations]
        QE --> QC --> QM
    end

    subgraph StateLayer["Internal State Layer"]
        S[S_t: leaky recurrent state<br/>+ arousal]
    end

    subgraph MemoryLayer["Memory Layer"]
        MF[fast trace]
        MS[slow trace]
        EB[episodic buffer]
    end

    subgraph Decision["Choice Formation Layer"]
        SC[Resonance scoring: R_mat . S_t]
        LI[Lateral-inhibition relaxation]
        TH[Threshold vs arousal-shifted bar]
        SC --> LI --> TH
    end

    X --> R
    R --> QE
    R -->|input summary x_bar| S
    QM -->|quantum contribution| S
    MF --> S
    MS --> S
    S --> SC
    R --> SC
    TH --> D[Decision D_t]
    D -->|outcome sign| S
    D -->|outcome sign| SC
    D -->|outcome sign| Q2[Quantum theta drift]
    Q2 -.-> QC
    D --> EB
    S -->|leaky-integrated by outcome| MF
    S -->|leaky-integrated by outcome| MS
```

**Data flow per step**: candidates are embedded (Representation Layer)
→ optionally passed through the Quantum Layer alongside a summary of the
current state → the Internal State Layer advances (`F`) using the input
summary, the Memory Layer's bias vector, and (if enabled) the quantum
contribution → the Choice Formation Layer (`H`) scores each candidate by
resonance with the new state and runs a competitive relaxation to
produce a decision → the Memory Layer updates (`G`) its traces from the
outcome → the State, Choice-Formation, and Quantum layers each apply a
small plasticity update based on the sign of the outcome (accept vs.
reject), closing the feedback loop.

## 7. Mathematical conceptual model

Let `C` be the candidate set offered at time `t`, `X_t` the embedded
representations of `C` (`x_i ∈ R^d`), `S_t ∈ R^n` the internal state,
`M_t = (trace_fast, trace_slow) ∈ R^n × R^n` the memory, and `D_t` the
decision.

**State transition** (`InternalState.step`):

```
S_(t+1) = (1 - λ) · S_t + λ · tanh( W_rec S_t + W_in x̄_t + b_mem(M_t) + a_t + q_t )
```

where `x̄_t = mean_i(x_i)`, `λ` is the leak rate, `W_rec` is a fixed
random matrix rescaled to a target spectral radius, `b_mem(M_t) = W_mem
(α·trace_fast + β·trace_slow)`, `a_t` is a scalar "arousal" bias, and
`q_t` is the (optional) quantum contribution (zero if the quantum layer
is disabled).

**Memory update** (`Memory.record`):

```
trace_fast_(t+1) = (1 - γ_f) trace_fast_t + γ_f · o_t · S_(t+1)
trace_slow_(t+1) = (1 - γ_s) trace_slow_t + γ_s · o_t · S_(t+1)
```

where `o_t ∈ {+1, -1}` is +1 if `D_t` accepted/selected, -1 if it
rejected all candidates, and `γ_s ≪ γ_f` (slow trace changes more
gradually, capturing longer-horizon drift).

**Decision formation** (`ChoiceFormation.decide`), NOT a hardcoded rule:

```
score_i = ⟨ S_(t+1), R x_i ⟩                      (resonance)
a_i(k+1) = relu( score_i - κ Σ_{j≠i} a_j(k) )       (lateral inhibition, k = 0..K)
winner = argmax_i a_i(K)
D_t = winner   if a_winner(K) > τ_0 - g·a_t
      reject   otherwise
```

`R` is a fixed-shape resonance matrix that is *itself* slowly updated
(see §"Plasticity" below) — it has no per-candidate entries and no
lookup semantics.

**Plasticity** (applied after every decision, using the sign
`σ = +1` if accepted else `-1`):

```
W_in  ← W_in  + η_S · σ · S_(t+1) x̄_t^T        (state input weights)
R     ← R     + η_H · σ · S_(t+1) x_winner^T    (resonance matrix)
a_(t+1) = a_t + ρ · (-σ - a_t)                   (arousal homeostasis)
θ_quantum ← θ_quantum + η_Q · σ · |sin(angles)|  (quantum parameters, if enabled)
```

All of `η_S, η_H, ρ, η_Q` are small, bounded step sizes (see
`configs/default.yaml`); weight matrices are norm-clipped to prevent
runaway growth.

**Quantum-classical interface**: implicit "quantum state" is carried
across steps entirely in the persistent variational parameters `θ` of
the backend (see §9); each step performs

```
angles_t = W_encode_state · S_t + W_encode_input · x̄_t
|ψ_t⟩ = RY(angles_t) |0⟩^⊗m  →  CNOT chain  →  RY(θ) |ψ_t⟩'
z_t = ( ⟨ψ_t'| Z_1 |ψ_t'⟩, ..., ⟨ψ_t'| Z_m |ψ_t'⟩ )   (exact expectation values)
q_t = c · W_decode · z_t
```

with coupling constant `c` (`coupling=0` exactly recovers the classical
baseline). **Limitation, stated explicitly**: `z_t` is a lossy,
real-valued summary of the post-measurement expectation values, not the
full statevector; no attempt is made to preserve quantum information
across steps beyond what is encoded in `θ`'s drift. This is a genuine
information bottleneck and is treated as such, not glossed over.

## 8. Quantum component explanation

- **Encoding**: a fixed random linear projection of the state and input
  summaries into `m` rotation angles (angle encoding), `m = n_qubits`
  (default 6).
- **Circuit**: `RY(angle_i)` per qubit → linear CNOT chain (entangling)
  → `RY(θ_i)` per qubit (variational layer).
- **Measurement**: exact `⟨Z_i⟩` expectation values via statevector
  simulation (Qiskit `Statevector` / PennyLane `default.qubit`) — no
  shot noise by default, which keeps the hybrid core exactly
  reproducible given a fixed seed (see `tests/test_reproducibility.py`).
- **What it does NOT do**: it does not use measurement as a random
  number generator standing in for the decision; the decision threshold
  and competition happen entirely afterward, in classical code, on the
  updated state `S_(t+1)`, which includes the quantum contribution as
  just one additive term among several.
- **Backends**: `qiskit` (Statevector simulation), `pennylane`
  (`default.qubit`), and `null` — a documented **classical
  approximation** of the *non-entangled* part of the same circuit (see
  `src/ema/quantum/null_backend.py`), used automatically when neither
  quantum library is installed, with a logged warning so this is never
  silent. This lets Experiment 5/10 specifically test whether
  entanglement (present in qiskit/pennylane, absent in the null
  approximation) matters.

## 9. Classical component explanation

Everything except the Quantum Layer: the `CandidateEmbedder` (§
Representation), `InternalState` (leaky recurrent dynamics + arousal +
Hebbian `W_in`), `Memory` (fast/slow leaky-integrator traces + episodic
buffer), and `ChoiceFormation` (resonance scoring + lateral-inhibition
competition + Hebbian `R`). `ClassicalCore` wires these together with
`quantum_layer = None`.

## 10. Hybrid feedback loop

`HybridCore` is identical to `ClassicalCore` except it also constructs a
`QuantumLayer`, whose `.step(state, input)` output is added into
`InternalState.step(..., quantum_contribution=...)`, and whose
`.update_after_decision(accepted)` drifts the backend's `θ` after every
decision — mirroring the classical plasticity rules with an independent
quantum-side adaptation mechanism. See
`tests/test_hybrid_core.py::test_zero_coupling_hybrid_close_to_classical_dynamics`
for the numerical control condition.

## 11. Input/output examples

```python
from ema.classical import ClassicalCore

core = ClassicalCore(seed=0)

core.choose(["red-triangle"])                 # -> 0 or 1
core.choose(["red-triangle"])                 # -> may differ from the call above

core.choose(["north", "south", "east", "west"])   # -> one of the four strings, or 0

core.choose([1, 2, 3.14, "unicorn", {"k": "v"}])  # arbitrary candidate types are fine
```

## 12. Experimental methodology

Every experiment in `experiments/expN_*.py` follows the same template:
state a falsifiable hypothesis, define the setup and independent
variables, define metrics computed by `ema.evaluation.metrics`, run,
and report the observation without over-interpreting it. Each script is
self-contained, seeded, and writes its results as JSON (+ figures where
relevant) to `results/`.

| # | Script | Question |
|---|---|---|
| 1 | `exp1_single_accept_reject.py` | Does repeated single-candidate accept/reject show structure beyond a fixed coin-flip rate? |
| 2 | `exp2_multi_candidate.py` | Does the system use rejection and non-uniform selection, vs. random/deterministic baselines? |
| 3 | `exp3_history_dependence.py` | Does prior input history change behavior on an identical subsequent probe? |
| 4 | `exp4_state_perturbation.py` | How sensitive is behavior to small state perturbations? |
| 5 | `exp5_classical_vs_quantum_vs_hybrid.py` | Does enabling the quantum layer change behavioral statistics? |
| 6–10 | see `docs/architecture.md` §Experiments | predictability, preference persistence/collapse, total rejection, state-complexity scaling |

## 13. Baselines

`ema.experiments.baselines`: `DeterministicRuleBaseline` (always picks
candidate 0), `RandomBaseline` (uniform random + configurable rejection
probability), `StateMachineBaseline` (3-state hand-written FSM),
`BanditBaseline` (epsilon-greedy bandit with an explicit scalar
self-reward). All share the cores' `.step()`/`.choose()` interface.

## 14. Metrics

`ema.evaluation.metrics`: `rejection_rate`, `choice_diversity`,
`decision_entropy` (Shannon entropy of the empirical outcome
distribution — used only where a distribution is explicitly
constructed), `temporal_consistency`, `preference_persistence`,
`state_sensitivity`, `history_dependence`,
`predictability_by_last_output`. See module docstrings for exact
definitions.

## 15. Limitations

- Small state/qubit dimensionality by design (interpretability over
  scale) — behavior at much larger dimensions is unexplored (see
  Experiment 10 / roadmap).
- The quantum layer's classical fallback (`NullQuantumBackend`) omits
  entanglement; results obtained without qiskit/pennylane installed
  characterize a *product-state approximation*, not the full circuit.
- `history_dependence` and perturbation-sensitivity metrics are
  behavioral/black-box, not a formal dynamical-systems (e.g. Lyapunov
  exponent) characterization.
- The embedding is a random projection with no semantic content;
  candidates that are similar to a human (e.g. "cat" / "kitten") are
  not represented as similar to the system.
- No claim is made, and none should be inferred, about consciousness,
  sentience, or moral status of this system (see §4).

## 16. Reproducibility

Given a fixed `seed` and configuration, `ClassicalCore` is exactly
reproducible (`tests/test_reproducibility.py`). `HybridCore` is exactly
reproducible when using the `null` or statevector-simulation `qiskit` /
`pennylane` backends (no shot noise). `core.snapshot()` /
`core.restore()` serialize full internal state, memory, resonance
matrix, and (for `HybridCore`) quantum backend parameters.

## 17. Installation

```bash
git clone <this-repo>
cd emergent-mind-architecture
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .                       # installs the `ema` package
pip install -r requirements-quantum.txt  # optional: real quantum backends
```

Python ≥ 3.10 required. CPU-only execution is fully supported (default
mode: classical or hybrid-with-null-backend).

## 18. Usage

```bash
# Run the test suite
pytest tests/ -v

# Run an experiment
python experiments/exp2_multi_candidate.py

# Build a core from a config file
python -c "
from ema.config import EMAConfig, build_core
cfg = EMAConfig.from_yaml('configs/default.yaml')
core = build_core(cfg)
print(core.choose(['A', 'B', 'C']))
"
```

## 19. Example experiments

```bash
python experiments/exp1_single_accept_reject.py
python experiments/exp2_multi_candidate.py
python experiments/exp3_history_dependence.py
python experiments/exp4_state_perturbation.py
python experiments/exp5_classical_vs_quantum_vs_hybrid.py
```

Each writes JSON results (and, for exp2/exp5, PNG figures) to `results/`.

## 20. Roadmap

See `docs/roadmap.md` for the full phased plan (Phase 1: minimal
classical core → Phase 7: real quantum hardware experiments). Phases
1–6 are implemented in this repository; Phase 7 (real hardware) is an
explicitly optional, not-yet-wired extension point (see
`docs/quantum_layer.md`).

## 21. Research questions

See §12 and `docs/architecture.md` for the full list (the ten questions
from the project brief: stable preferences, choice change over time,
state-dependent divergence, total rejection, path dependence, history
influence, emergent patterns, predictability, quantum-vs-classical
divergence, and entanglement's specific contribution).

## 22. Ethical and scientific limitations

This is a small-scale research prototype, not a validated cognitive or
psychological model of anything. It should not be used to make claims
about AI sentience, used as a component in decisions with real-world
stakes for people, or cited as evidence for or against any position on
machine consciousness. All quantitative claims in this README are
scoped to the specific metrics and experiments in this repository and
should be reproduced independently before being relied upon.

## License

MIT — see [LICENSE](LICENSE).
