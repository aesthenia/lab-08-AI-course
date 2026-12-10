"""Q-learning that can be stopped and continued.

The loop is the same as ``run_q_learning`` in ``lab08_core``, but everything it needs to continue
(the table, the visit counts, both random generators, the shop and the current stock) is kept in a
``TrainState`` that can be saved and loaded. So training A days and then B more days gives the same
table, bit for bit, as training A + B days in one go.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn import GAMMA
from shoplearn.learners import epsilon_greedy, q_update


@dataclass(frozen=True)
class Settings:
    """What defines a training run. These must match when a run is resumed."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2


@dataclass
class TrainState:
    """Everything needed to continue training later."""

    settings: Settings
    days_trained: int
    q: np.ndarray          # (11, 11), -inf on orders that do not fit
    visits: np.ndarray     # (11, 11), number of updates of each (state, action) pair
    env_state: dict        # InventoryEnv.get_state(): stock, day in episode, demand generator
    agent_rng_state: dict  # bit_generator.state of the exploration generator
    state: int             # the stock the next day starts with


def params_for(settings: Settings) -> ShopParams:
    return ShopParams(order_fixed_cost=settings.fee)


def new_state(settings: Settings) -> TrainState:
    """The state before day 1, seeded exactly as ``run_q_learning`` seeds it."""
    params = params_for(settings)
    env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
    agent_rng = np.random.default_rng(agent_seed)
    env = InventoryEnv(params)
    mask = legal_mask(params)
    q = np.zeros(mask.shape)
    q[~mask] = -np.inf
    state, _ = env.reset(seed=env_seed)
    return TrainState(settings, 0, q, np.zeros(mask.shape), env.get_state(),
                      agent_rng.bit_generator.state, int(state))


def train(ts: TrainState, days: int) -> TrainState:
    """Run ``days`` more days of Q-learning from ``ts`` and return the new state (``ts`` is not changed)."""
    s = ts.settings
    params = params_for(s)
    mask = legal_mask(params)
    env = InventoryEnv(params)
    env.set_state(ts.env_state)
    agent_rng = np.random.default_rng(0)
    agent_rng.bit_generator.state = ts.agent_rng_state
    q, visits, state = ts.q.copy(), ts.visits.copy(), ts.state

    for _ in range(days):
        action = int(epsilon_greedy(q, state, s.epsilon, mask, agent_rng))
        next_state, reward, terminated, truncated, _ = env.step(action)
        step = s.alpha / (1.0 + visits[state, action] / s.half_life)
        visits[state, action] += 1
        q_update(q, state, action, reward, next_state, step, GAMMA, mask)
        state = next_state
        if terminated or truncated:
            state, _ = env.reset()  # seed=None keeps the demand stream going, as in run_q_learning

    return TrainState(s, ts.days_trained + days, q, visits, env.get_state(),
                      agent_rng.bit_generator.state, int(state))
