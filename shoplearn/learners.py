"""My three functions from Lab 07 (same signatures)."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Return q[s, a] = R[s, a] + gamma * sum over s2 of P[a, s, s2] * v[s2] (shape: states x actions)."""
    expected_next = p_next @ v            # shape (actions, states)
    return reward + gamma * expected_next.T


def epsilon_greedy(q, state, epsilon, mask, rng):
    """With probability epsilon a random legal order, otherwise the best legal order."""
    legal = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal))
    return int(legal[np.argmax(q[state, legal])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Move q[state, action] a step alpha towards reward + gamma * max legal Q of the next state."""
    best_next = np.max(q[next_state][mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
