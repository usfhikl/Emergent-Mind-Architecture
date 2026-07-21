import numpy as np

from ema.decision.choice_formation import ChoiceFormation, ChoiceFormationConfig


def test_single_candidate_accept_or_reject():
    cf = ChoiceFormation(ChoiceFormationConfig(state_dim=8, repr_dim=8, seed=0, base_threshold=-10))
    reprs = np.random.default_rng(0).normal(size=(1, 8))
    reprs /= np.linalg.norm(reprs)
    state = np.ones(8)
    decision = cf.decide(["only"], reprs, state, arousal=0.0)
    # very negative threshold -> must accept
    assert decision.selected_index == 0
    assert decision.as_output() == 1


def test_reject_all_when_threshold_too_high():
    cf = ChoiceFormation(ChoiceFormationConfig(state_dim=8, repr_dim=8, seed=0, base_threshold=1000))
    reprs = np.random.default_rng(1).normal(size=(3, 8))
    state = np.ones(8)
    decision = cf.decide(["A", "B", "C"], reprs, state, arousal=0.0)
    assert decision.rejected
    assert decision.as_output() == 0


def test_multi_candidate_selects_one_or_rejects():
    cf = ChoiceFormation(ChoiceFormationConfig(state_dim=8, repr_dim=8, seed=2))
    reprs = np.random.default_rng(2).normal(size=(4, 8))
    state = np.random.default_rng(3).normal(size=8)
    decision = cf.decide(["A", "B", "C", "D"], reprs, state, arousal=0.0)
    out = decision.as_output()
    assert out in ("A", "B", "C", "D", 0)


def test_no_random_sampling_determinism():
    """Same state + same reprs + same R must give the same decision."""
    cf1 = ChoiceFormation(ChoiceFormationConfig(state_dim=6, repr_dim=6, seed=5))
    cf2 = ChoiceFormation(ChoiceFormationConfig(state_dim=6, repr_dim=6, seed=5))
    reprs = np.random.default_rng(9).normal(size=(3, 6))
    state = np.random.default_rng(10).normal(size=6)
    d1 = cf1.decide(["A", "B", "C"], reprs, state, arousal=0.1)
    d2 = cf2.decide(["A", "B", "C"], reprs, state, arousal=0.1)
    assert d1.selected_index == d2.selected_index
    assert np.allclose(d1.scores, d2.scores)


def test_hebbian_update_changes_resonance_matrix():
    cf = ChoiceFormation(ChoiceFormationConfig(state_dim=6, repr_dim=6, seed=1))
    reprs = np.random.default_rng(1).normal(size=(2, 6))
    state = np.random.default_rng(1).normal(size=6)
    cf.decide(["A", "B"], reprs, state, arousal=0.0)
    R_before = cf.R.copy()
    cf.update_after_decision(state, accepted=True)
    assert not np.allclose(R_before, cf.R)
