import numpy as np

from ema.memory.memory import Memory, MemoryConfig
from ema.core.types import Decision, StepRecord


def _fake_step_record(idx, rejected):
    decision = Decision(
        candidates=["x"], selected_index=None if rejected else 0, scores=[0.0], confidence=0.0
    )
    return StepRecord(step_index=idx, input_candidates=["x"], decision=decision, state_snapshot=None)


def test_memory_traces_update():
    mem = Memory(MemoryConfig(dim=6, seed=0))
    before = mem.fast_trace.copy()
    state_vector = np.ones(6)
    mem.record(_fake_step_record(0, rejected=False), state_vector)
    assert not np.allclose(before, mem.fast_trace)


def test_bias_vector_changes_direction_with_outcome():
    mem_accept = Memory(MemoryConfig(dim=6, seed=0))
    mem_reject = Memory(MemoryConfig(dim=6, seed=0))
    state_vector = np.ones(6)

    for _ in range(20):
        mem_accept.record(_fake_step_record(0, rejected=False), state_vector)
        mem_reject.record(_fake_step_record(0, rejected=True), state_vector)

    bias_accept = mem_accept.bias_vector()
    bias_reject = mem_reject.bias_vector()
    # Same W_mem (same seed), opposite outcome signs -> roughly opposite bias
    cos = np.dot(bias_accept, bias_reject) / (
        np.linalg.norm(bias_accept) * np.linalg.norm(bias_reject) + 1e-12
    )
    assert cos < 0


def test_episodic_buffer_capacity():
    mem = Memory(MemoryConfig(dim=4, seed=0, short_term_capacity=5))
    for i in range(10):
        mem.record(_fake_step_record(i, rejected=False), np.zeros(4))
    assert len(mem.episodic) == 5
    assert mem.episodic[0].step_index == 5  # oldest 5 dropped


def test_snapshot_restore():
    mem = Memory(MemoryConfig(dim=4, seed=1))
    mem.record(_fake_step_record(0, rejected=False), np.ones(4))
    snap = mem.snapshot()
    mem.record(_fake_step_record(1, rejected=True), np.ones(4) * 2)
    mem.restore(snap)
    assert len(mem.episodic) == 1
    assert mem.episodic[0].step_index == 0
