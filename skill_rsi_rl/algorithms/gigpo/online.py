"""GiGPO for frozen, finite-action memory trajectories."""

from . import runtime
from .credit import group_steps, prefix_groups, standardized, trajectory_credit


def advantages(rows, rewards, *, gamma, step_weight, encode=None):
    result = trajectory_credit(rows, rewards)
    states, returns = group_steps(rows, rewards, gamma)
    for group in prefix_groups(states):
        local = standardized([returns[key] for key in group])
        for (i, t), value in zip(group, local, strict=True):
            result[i][t] += step_weight * value
    return result


def main():
    parser = runtime.parser(__doc__)
    parser.add_argument("--step-weight", type=runtime.nonnegative, default=1.0,
                        help="weight of the standardized within-state advantage")
    runtime.launch(parser, advantages)
