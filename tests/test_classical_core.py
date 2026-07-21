import pytest

from ema.classical import ClassicalCore


def test_single_candidate_output_is_binary():
    core = ClassicalCore(seed=0, state_dim=10, repr_dim=8)
    for _ in range(15):
        out = core.choose(["token"])
        assert out in (0, 1)


def test_multi_candidate_output_is_candidate_or_zero():
    core = ClassicalCore(seed=0, state_dim=10, repr_dim=8)
    candidates = ["A", "B", "C"]
    for _ in range(15):
        out = core.choose(candidates)
        assert out == 0 or out in candidates


def test_empty_candidates_raises():
    core = ClassicalCore(seed=0)
    with pytest.raises(ValueError):
        core.step([])


def test_history_grows():
    core = ClassicalCore(seed=0)
    for _ in range(5):
        core.step(["A", "B"])
    assert len(core.history) == 5


def test_same_input_can_produce_different_decisions_over_time():
    """A core run for many steps on the SAME repeated multi-candidate
    input should not be forced to output the same thing every time,
    because its internal state/memory evolve."""
    core = ClassicalCore(seed=7, state_dim=12, repr_dim=10)
    outputs = [core.choose(["A", "B", "C"]) for _ in range(80)]
    assert len(set(outputs)) >= 2, "expected at least some variation over 80 steps"


def test_rejection_is_possible():
    """Over enough steps, at least one rejection (output 0) should occur
    for a typical configuration."""
    core = ClassicalCore(seed=3, state_dim=10, repr_dim=8)
    outputs = [core.choose(["A", "B", "C", "D"]) for _ in range(100)]
    assert 0 in outputs
