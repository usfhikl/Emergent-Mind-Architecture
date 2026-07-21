"""
Visualization helpers.

Every function here saves a matplotlib figure to disk and returns the
path. These plots are descriptive/diagnostic only -- axis labels are
kept literal (e.g. "state L2 norm", "selected candidate index") and no
function here draws conclusions about consciousness or awareness; that
interpretation is explicitly out of scope for this project (see
README.md, "What this project is NOT").
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Sequence

import numpy as np


def _ensure_dir(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def plot_state_trajectory(state_trajectory: np.ndarray, out_path: str, title: str = "Internal state trajectory") -> str:
    import matplotlib.pyplot as plt

    _ensure_dir(out_path)
    fig, ax = plt.subplots(figsize=(8, 4))
    norms = np.linalg.norm(state_trajectory, axis=1)
    ax.plot(norms, color="#2b6cb0")
    ax.set_xlabel("step")
    ax.set_ylabel("state L2 norm")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_decision_history(outputs: Sequence, out_path: str, title: str = "Decision history") -> str:
    import matplotlib.pyplot as plt

    _ensure_dir(out_path)
    labels = [str(o) for o in outputs]
    unique_labels = sorted(set(labels))
    label_to_y = {lab: i for i, lab in enumerate(unique_labels)}
    ys = [label_to_y[lab] for lab in labels]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.scatter(range(len(ys)), ys, s=10, color="#2b6cb0")
    ax.set_yticks(range(len(unique_labels)))
    ax.set_yticklabels(unique_labels)
    ax.set_xlabel("step")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_selection_frequency(outputs: Sequence, out_path: str, title: str = "Selection frequency") -> str:
    import matplotlib.pyplot as plt

    _ensure_dir(out_path)
    counts = Counter(str(o) for o in outputs)
    labels, values = zip(*sorted(counts.items(), key=lambda kv: -kv[1]))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, values, color="#2b6cb0")
    ax.set_ylabel("count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_comparison(
    series_by_label: dict,
    out_path: str,
    title: str = "Comparison",
    ylabel: str = "value",
) -> str:
    """series_by_label: {"classical": [...], "hybrid": [...]} of equal
    or unequal length numeric sequences (e.g. rolling acceptance rate)."""
    import matplotlib.pyplot as plt

    _ensure_dir(out_path)
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, series in series_by_label.items():
        ax.plot(series, label=label)
    ax.set_xlabel("step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def rolling_acceptance_rate(outputs: Sequence, window: int = 20) -> np.ndarray:
    accepted = np.array([0.0 if o == 0 else 1.0 for o in outputs])
    if len(accepted) < window:
        return accepted
    kernel = np.ones(window) / window
    return np.convolve(accepted, kernel, mode="valid")
