import numpy as np

from ema.state.internal_state import InternalState, InternalStateConfig


def test_state_changes_over_time():
    state = InternalState(InternalStateConfig(dim=8, seed=1))
    v0 = state.vector.copy()
    x = np.random.default_rng(0).normal(size=8)
    mem = np.zeros(8)
    state.step(x, mem)
    assert not np.allclose(v0, state.vector), "state must change after a step"


def test_same_input_different_state_can_differ():
    """Same input driven from two different states should generally
    produce different resulting states (state matters, not just input)."""
    cfg = InternalStateConfig(dim=8, seed=1)
    s1 = InternalState(cfg)
    s2 = InternalState(cfg)
    s2.vector = np.ones(8) * 0.5  # perturb s2's starting state

    x = np.random.default_rng(0).normal(size=8)
    mem = np.zeros(8)
    v1 = s1.step(x, mem)
    v2 = s2.step(x, mem)
    assert not np.allclose(v1, v2)


def test_snapshot_restore_roundtrip():
    state = InternalState(InternalStateConfig(dim=6, seed=2))
    x = np.random.default_rng(1).normal(size=6)
    state.step(x, np.zeros(6))
    state.update_after_decision(x, accepted=True)

    snap = state.snapshot()
    v_before = state.vector.copy()

    # mutate state further
    state.step(x, np.zeros(6))
    assert not np.allclose(state.vector, v_before)

    # restore and confirm we're back
    state.restore(snap)
    assert np.allclose(state.vector, v_before)


def test_arousal_bounded():
    state = InternalState(InternalStateConfig(dim=4, seed=3))
    x = np.zeros(4)
    for _ in range(200):
        state.update_after_decision(x, accepted=True)
    assert -2.0 <= state.arousal <= 2.0
