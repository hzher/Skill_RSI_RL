"""Group-local coordinates include forced transitions, even though they have no loss."""

from collections import defaultdict
from statistics import fmean, stdev

from ...contracts import digest

EPS = 1e-6


def standardized(values):
    if len(values) < 2 or min(values) == max(values):
        return [0.0] * len(values)
    mean, scale = fmean(values), stdev(values) + EPS
    return [(value - mean) / scale for value in values]


def trajectory_credit(rows, rewards):
    return [[value] * len(row["decisions"])
            for row, value in zip(rows, standardized(rewards), strict=True)]


def group_steps(rows, rewards, gamma):
    """Return observation histories and discounted terminal returns by (replica, step)."""
    states, returns = [], {}
    for i, (row, reward) in enumerate(zip(rows, rewards, strict=True)):
        history = [digest(step["state"]) for step in row["decisions"]]
        states.append(history)
        for t in reversed(range(len(history))):
            returns[i, t] = reward
            reward *= gamma
    return states, returns


def prefix_groups(states, depth=1):
    groups = defaultdict(list)
    for i, history in enumerate(states):
        for t in range(depth - 1, len(history)):
            groups[tuple(history[t + 1 - depth:t + 1])].append((i, t))
    return groups.values()
