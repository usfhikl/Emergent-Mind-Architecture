# Benchmarks

Performance (not behavioral) benchmarks belong here -- e.g. wall-clock
time per `.step()` call as a function of `state_dim` and `n_qubits`,
for classical vs. hybrid cores and across quantum backends. Behavioral
comparisons (does the system behave differently, not just run at a
different speed) belong in `experiments/`, not here.

Suggested starting benchmark:

```python
import time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from ema.classical import ClassicalCore

for dim in (8, 16, 32, 64, 128):
    core = ClassicalCore(seed=0, state_dim=dim, repr_dim=dim)
    t0 = time.perf_counter()
    for _ in range(200):
        core.choose(["A", "B", "C"])
    dt = time.perf_counter() - t0
    print(f"state_dim={dim}: {dt/200*1000:.3f} ms/step")
```
