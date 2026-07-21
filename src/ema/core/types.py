"""
Core data types shared across the Emergent Mind Architecture (EMA).

These types intentionally carry NO decision logic. They exist purely to
give the rest of the system a stable, typed vocabulary for talking about
candidates, decisions and the record of a single "step" of cognition.

Design note
-----------
`Decision` distinguishes between:
  - a *selection* among N candidates (index into the candidate list), and
  - a *rejection* (all candidates rejected, encoded as `selected_index=None`).

For the single-candidate accept/reject case, callers pass a candidate list
of length 1; `selected_index=0` means "accept", `selected_index=None`
means "reject". This keeps a single decision pathway for both the N=1 and
N>1 cases, which is important scientifically: we do not want two separate
code paths that could silently encode different (hardcoded) behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence
import time


Candidate = Any  # str, int, float, sequence, or structured object


@dataclass(frozen=True)
class Decision:
    """The outcome of a single choice-formation event.

    Attributes:
        candidates: The candidates that were considered, in order.
        selected_index: Index into `candidates` of the chosen item, or
            None if all candidates were rejected.
        scores: Raw resonance/affinity scores computed for each candidate
            (for interpretability / analysis only -- not used to justify
            the decision after the fact).
        confidence: A scalar in [0, 1] summarizing how decisively the
            winning candidate separated from the field (or, for a
            rejection, how far the best candidate was from the acceptance
            threshold).
        timestamp: Wall-clock time the decision was produced.
        metadata: Free-form extra diagnostic information (e.g. quantum
            expectation values, state norms) for analysis and
            visualization. Never used as an input to future decisions
            except via the explicit Memory/State update functions.
    """

    candidates: Sequence[Candidate]
    selected_index: Optional[int]
    scores: Sequence[float]
    confidence: float
    timestamp: float = field(default_factory=time.time)
    metadata: dict = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        return self.selected_index is None

    @property
    def selected_candidate(self) -> Optional[Candidate]:
        if self.selected_index is None:
            return None
        return self.candidates[self.selected_index]

    def as_output(self):
        """Return the value the outside world sees.

        - Single candidate, accepted -> 1
        - Single candidate, rejected -> 0
        - Multiple candidates, one selected -> that candidate
        - Multiple candidates, none selected -> 0
        """
        if len(self.candidates) == 1:
            return 0 if self.rejected else 1
        return 0 if self.rejected else self.selected_candidate


@dataclass
class StepRecord:
    """A full record of one system step, used for memory and analysis."""

    step_index: int
    input_candidates: Sequence[Candidate]
    decision: Decision
    state_snapshot: Any  # opaque, backend-defined (e.g. np.ndarray)
    quantum_snapshot: Optional[Any] = None
