"""
Candidate Representation Layer.

Maps arbitrary candidate objects (strings, numbers, sequences, structured
data) into a fixed-dimensional real vector space R^d.

Research rationale
-------------------
The embedding must NOT encode any notion of "goodness" or preference --
it is purely a representational map, analogous to how a sensory system
converts stimuli into neural firing patterns before any evaluation
happens. Two different candidates should (with high probability) map to
different vectors; the *same* candidate should always map to the *same*
vector (representational stability), so that any variation in the
system's decisions about that candidate must come from the internal
state / memory, not from representational noise.

Implementation
---------------
We use a deterministic hashing-based random projection:
  1. Canonicalize the candidate to bytes.
  2. Seed a local PRNG from a stable hash of those bytes.
  3. Draw a d-dimensional vector from that PRNG and L2-normalize it.

This is a standard "hash embedding" / random-projection technique. It
carries no semantic or preferential information about the candidate --
it is a stable but otherwise unstructured coordinate in representation
space, which is exactly what we want: all "meaning" a candidate
acquires must come from how the internal state resonates with its
coordinate over time, not from the coordinate itself.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np


def _canonical_bytes(candidate: Any) -> bytes:
    """Produce a stable byte representation of a candidate.

    Falls back through several strategies to stay dependency-free and
    deterministic across processes (unlike Python's built-in `hash`,
    which is randomized per-process for strings).
    """
    if isinstance(candidate, (bytes, bytearray)):
        return bytes(candidate)
    if isinstance(candidate, str):
        return candidate.encode("utf-8")
    if isinstance(candidate, (int, float, bool)):
        return repr(candidate).encode("utf-8")
    if isinstance(candidate, (list, tuple)):
        return b"|".join(_canonical_bytes(c) for c in candidate)
    if isinstance(candidate, dict):
        items = sorted(candidate.items(), key=lambda kv: str(kv[0]))
        return b"|".join(
            _canonical_bytes(k) + b"=" + _canonical_bytes(v) for k, v in items
        )
    # Fallback: stable repr. Not guaranteed stable for exotic objects,
    # but adequate for the research scope of this project.
    return repr(candidate).encode("utf-8")


def candidate_seed(candidate: Any) -> int:
    """Derive a deterministic 63-bit integer seed from a candidate."""
    digest = hashlib.sha256(_canonical_bytes(candidate)).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) & 0x7FFFFFFFFFFFFFFF


class CandidateEmbedder:
    """Deterministic hash-based embedding of candidates into R^d.

    Parameters
    ----------
    dim:
        Dimensionality of the representation space.
    salt:
        Optional integer mixed into every seed. Changing the salt yields
        a *different but internally consistent* representation space --
        useful for testing whether decisions are an artifact of a
        particular embedding rather than of the architecture.
    """

    def __init__(self, dim: int = 16, salt: int = 0):
        if dim <= 0:
            raise ValueError("dim must be a positive integer")
        self.dim = dim
        self.salt = int(salt)
        self._cache: dict[int, np.ndarray] = {}

    def embed(self, candidate: Any) -> np.ndarray:
        """Return the (cached) unit vector representation of `candidate`."""
        seed = (candidate_seed(candidate) ^ (self.salt * 0x9E3779B97F4A7C15)) & 0x7FFFFFFFFFFFFFFF
        cached = self._cache.get(seed)
        if cached is not None:
            return cached
        rng = np.random.default_rng(seed)
        vec = rng.normal(size=self.dim)
        norm = np.linalg.norm(vec)
        vec = vec / norm if norm > 0 else vec
        self._cache[seed] = vec
        return vec

    def embed_many(self, candidates) -> np.ndarray:
        """Embed a sequence of candidates -> shape (N, dim) array."""
        return np.stack([self.embed(c) for c in candidates], axis=0)
