# Notebooks

This directory is intended for exploratory Jupyter notebooks built on
top of the `ema` package (e.g. interactive re-runs of the experiments in
`experiments/` with inline plots). No notebooks are checked in by
default to keep the repository dependency-light and diff-friendly;
add your own with:

```bash
pip install jupyter
jupyter notebook
```

A minimal starting cell:

```python
import sys; sys.path.insert(0, "../src")
from ema.classical import ClassicalCore

core = ClassicalCore(seed=0)
[core.choose(["A", "B", "C"]) for _ in range(50)]
```
