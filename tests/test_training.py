"""The part that remembers: same table as run_q_learning, and resume == one long run."""

import numpy as np
import pytest

from lab08_core import ShopParams, run_q_learning
from shoplearn import GAMMA
from shoplearn.checkpoint import load, save
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import Settings, new_state, train


def reference_q(fee, seed, days, **kw):
    """The table run_q_learning builds, captured through the update function."""
    captured = {}

    def update(q, *args):
        q_update(q, *args)
        captured["q"] = q

    run_q_learning(ShopParams(order_fixed_cost=fee), GAMMA, days, seed, epsilon_greedy, update, **kw)
    return captured["q"]


@pytest.mark.parametrize("fee,seed,days", [(0, 0, 1), (200, 3, 250), (50, 7, 1234)])
def test_matches_run_q_learning(fee, seed, days):
    ts = train(new_state(Settings(fee, seed)), days)
    assert np.array_equal(ts.q, reference_q(fee, seed, days))


def test_matches_run_q_learning_with_other_settings():
    s = Settings(fee=100, seed=1, alpha=0.3, half_life=float("inf"), epsilon=0.5)
    ts = train(new_state(s), 700)
    ref = reference_q(100, 1, 700, alpha=0.3, alpha_half_life=float("inf"), epsilon=0.5)
    assert np.array_equal(ts.q, ref)


@pytest.mark.parametrize("a,b", [(1, 1), (99, 1), (100, 1), (100, 100), (137, 263), (1, 500)])
def test_resume_through_file_is_bit_identical(tmp_path, a, b):
    s = Settings(fee=200, seed=5)
    path = tmp_path / "ck.json"
    save(train(new_state(s), a), path)
    resumed = train(load(path), b)
    straight = train(new_state(s), a + b)
    assert resumed.q.tobytes() == straight.q.tobytes()
    assert resumed.days_trained == a + b


def test_three_sessions_equal_one(tmp_path):
    s = Settings(fee=250, seed=2)
    path = tmp_path / "ck.json"
    ts = new_state(s)
    for days in (40, 160, 300):
        save(train(ts, days), path)
        ts = load(path)
    assert ts.q.tobytes() == train(new_state(s), 500).q.tobytes()


def test_resume_does_not_replay_old_days(tmp_path, monkeypatch):
    """Resuming for B days must run exactly B days, not A + B."""
    import shoplearn.training as training

    path = tmp_path / "ck.json"
    save(train(new_state(Settings(0, 0)), 300), path)
    calls = []
    real = training.epsilon_greedy
    monkeypatch.setattr(training, "epsilon_greedy", lambda *a: calls.append(1) or real(*a))
    train(load(path), 20)
    assert len(calls) == 20


def test_same_input_same_output():
    s = Settings(fee=200, seed=9)
    assert train(new_state(s), 400).q.tobytes() == train(new_state(s), 400).q.tobytes()
