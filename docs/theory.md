# Theory

## Why a reservoir-style recurrent state, not a neural network trained on labels?

There is no label to train against: the entire point of the project is
that no one — not the developer, not a loss function — specifies what
the "correct" decision is for a given candidate. A supervised or
reward-driven system requires exactly the kind of externally supplied
preference this project is designed to avoid. A leaky, nonlinear
recurrent map with a fixed (but *self-modified*) recurrent matrix
(similar in spirit to reservoir computing / echo state networks) gives
genuine, inspectable, path-dependent dynamics without requiring a
training signal.

## Why Hebbian plasticity keyed on the system's own decision sign, not a reward function?

A reward function needs someone to define "reward for what." Hebbian
plasticity keyed on the sign of the system's own output ("this state
led me to accept" / "this state led me to reject") is a much weaker,
self-referential update: it makes the system's future behavior more
internally consistent with its past behavior, without importing any
notion of *which* behavior is good. This is the precise mechanism that
allows "preferences" (in the behavioral, not phenomenological, sense —
see README §4) to emerge and persist, and also the mechanism
Experiments 7-9 study to see when/whether it leads to collapse.

## Why lateral inhibition instead of softmax/argmax?

`argmax` over raw resonance scores would make the decision a single
arithmetic comparison — arguably still "just a rule," even if the
scores themselves come from a rich state. Lateral inhibition (relaxing
a competitive network for several steps before reading off a winner) is
a standard model in computational neuroscience for turning graded,
distributed evidence into a discrete choice through *recurrent
interaction between all candidates*, which is closer to the brief's
requirement that "multiple internal candidate evaluations interact
before a decision emerges." It is still fully deterministic given the
scores (no randomness), but it is not a single comparison operation.

## Why is "arousal" a scalar, not learned end-to-end?

Keeping arousal a simple homeostatic scalar (rather than another
trained parameter) keeps its role legible: it is explicitly the
mechanism that prevents the system from settling into
always-accept/always-reject forever, and Experiment 9 can directly
attribute rejection-regime exits to it because it is the only part of
the threshold computation that moves on its own.

## Why keep the quantum circuit small and product-plus-one-entangling-layer, rather than deep?

Two reasons. First, exact statevector simulation costs O(2^m) in
qubits `m`; keeping `m` small (default 6) keeps the hybrid core
fast enough to run the same experiment suite as the classical core.
Second, and more important scientifically: a *shallow, well-understood*
circuit (single entangling layer) makes it possible to build an honest,
partially-equivalent classical approximation (`NullQuantumBackend`,
which reproduces the non-entangled part exactly) — which is what makes
Experiment 5/10's "does entanglement specifically matter" comparison
meaningful rather than comparing two arbitrarily different systems.

## What "emergent" means and doesn't mean here

"Emergent" is used in this project in the narrow computational sense:
the decision function `D_t = H(X_t, S_t, M_t)` is not implemented as a
direct rule from candidate to decision; it is the outcome of iterating
a lower-level dynamical system whose parameters are themselves shaped
by the system's own history. This is a standard usage in complex
systems / dynamical systems research. It does **not** imply, and this
project does not claim, emergence of subjective experience, semantic
understanding, or agency in any philosophically loaded sense.
