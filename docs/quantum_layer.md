# Quantum Layer

## Which library, and why

- **Qiskit** (`qiskit` + built-in `Statevector`/`SparsePauliOp`): the
  most widely used quantum SDK; used here purely for exact statevector
  simulation, not hardware access. Chosen as the primary backend for
  its stability and because `Statevector.expectation_value` gives exact
  (not sampled) expectation values, keeping the hybrid core
  deterministic given a fixed seed.
- **PennyLane** (`default.qubit` device): a second, independent
  implementation of the *same* circuit, included so cross-library
  agreement can be spot-checked (a basic correctness sanity check) and
  so users already in the PennyLane ecosystem (e.g. for future gradient
  -based extensions) have a native entry point.
- **NOT included**: Cirq, TensorFlow Quantum, generic quantum
  optimization libraries. These were evaluated and excluded because
  they would duplicate Qiskit/PennyLane's role here (statevector
  simulation of a shallow circuit) without adding a genuinely new
  capability this project uses. Per the project brief's instruction not
  to import libraries without a clear research reason, they are left
  out; `requirements-quantum.txt` documents this decision inline.

## What the circuit does

Per call to `evolve_and_measure(classical_summary, input_summary)`
(both length-`n_qubits` real vectors, produced by fixed random
projections of the state and input embeddings — see
`QuantumLayer.step`):

1. **Encode**: `RY(classical_summary_i + input_summary_i)` on qubit `i`.
   This is a standard angle-encoding feature map: it embeds an
   `n_qubits`-dimensional real vector as single-qubit rotation angles.
2. **Entangle**: a linear chain of `CNOT(i, i+1)` gates. This is what
   makes the resulting state genuinely multi-qubit-correlated
   (entangled) rather than a product of independent single-qubit
   states — the key structural feature the classical `NullQuantumBackend`
   omits.
3. **Variational layer**: `RY(theta_i)` on qubit `i`, where `theta` is
   owned by the backend instance and persists across calls.
4. **Measure**: exact `⟨Z_i⟩` for each qubit via the simulated
   statevector (no shot sampling by default).

## What the circuit does NOT do

- It does not use measurement outcomes as a random number generator for
  the decision. The decision is made downstream, deterministically,
  from the classical state `S_(t+1)` (which *includes* the quantum
  contribution as one additive term).
- It does not attempt amplitude encoding of the full internal state
  (which would need `2^n` amplitudes for an `n`-dimensional classical
  state — infeasible and unnecessary at this scale).
- It does not persist an explicit statevector across steps. What
  persists is `theta`; each call re-prepares the circuit from the
  current classical summary. This is a deliberate simplification (see
  `docs/theory.md` and README §7's explicit statement of this
  limitation).

## Parameter drift ("plasticity") — not gradient descent

`update_after_decision(accepted)` nudges `theta` by
`± drift_rate · |sin(angles + theta)|` (the `+` if the system accepted,
`-` if it rejected). This is loosely inspired by the parameter-shift
rule used in variational quantum algorithms (the sensitivity term
`|sin(...)|` mirrors the derivative of an expectation value with
respect to a rotation angle) but is **not** gradient descent against any
loss function — there is no loss function, since there is no external
label. It is best understood as a quantum-side analogue of the
classical Hebbian updates: "drift towards states that would have
produced a stronger version of what I already did."

## Backend selection & fallback

```python
from ema.quantum.backend import create_backend

backend = create_backend(preferred="auto")  # tries qiskit, then pennylane, then null
```

`preferred` can be `"auto"`, `"qiskit"`, `"pennylane"`, or `"null"`.
`allow_classical_fallback=False` makes an unavailable backend raise
`RuntimeError` instead of silently falling back — use this in any
context where you specifically need to confirm a real quantum backend
ran (e.g. before publishing results as "quantum simulation," not
"classical approximation").

## Real hardware (not wired in by default)

Per the project brief, the system does not require hardware access to
run, and none is attempted by default. To extend `QiskitVariationalBackend`
to a real device, replace the `Statevector.from_instruction(qc)` call
with a `Sampler`/`Estimator` primitive bound to an
`IBMBackend`/`Provider`, and switch expectation-value computation to
shot-based estimation (accepting the resulting non-determinism, which
would need to be reflected in the reproducibility tests — see
`tests/test_reproducibility.py`, which currently assumes exact,
shot-free simulation).
