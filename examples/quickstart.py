"""
Quickstart: build a classical core and a hybrid core, run both on a
single-candidate accept/reject task and a multi-candidate select-or-
reject task, and print a short behavioral summary.

Run with:
    python examples/quickstart.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from ema.classical import ClassicalCore
from ema.hybrid import HybridCore
from ema.evaluation import metrics as M


def main():
    print("=== Emergent Mind Architecture: Quickstart ===\n")

    core = ClassicalCore(seed=0, state_dim=16, repr_dim=12)

    print("Single-candidate accept/reject on 'blue-circle', 20 steps:")
    outputs = [core.choose(["blue-circle"]) for _ in range(20)]
    print(" ", outputs)

    print("\nMulti-candidate selection over ['north','south','east','west'], 20 steps:")
    outputs2 = [core.choose(["north", "south", "east", "west"]) for _ in range(20)]
    print(" ", outputs2)

    summary = M.summarize(core.history)
    print("\nBehavioral summary (this run):")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n--- Hybrid core (quantum layer) ---")
    hybrid = HybridCore(seed=0, state_dim=16, repr_dim=12)
    print("Quantum backend in use:", hybrid.describe_quantum_backend())
    outputs3 = [hybrid.choose(["north", "south", "east", "west"]) for _ in range(20)]
    print(" ", outputs3)


if __name__ == "__main__":
    main()
