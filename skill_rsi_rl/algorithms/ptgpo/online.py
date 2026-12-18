"""PTGPO for finite actions, with one suffix tree per anchor state."""

import argparse
from collections import defaultdict
from statistics import fmean, stdev

from ...contracts import digest
from ..gigpo import runtime
from ..gigpo.credit import EPS, group_steps, prefix_groups, trajectory_credit


def advantages(rows, rewards, *, gamma, max_depth, min_expand, encode=None):
    states, returns = group_steps(rows, rewards, gamma)
    actions = [[digest(step["action"]) for step in row["decisions"]] for row in rows]
    result = trajectory_credit(rows, rewards)
    for root in prefix_groups(states):
        if len(root) < min_expand:
            continue
        scale = stdev(returns[key] for key in root)
        if not scale:
            continue
        # Each member keeps its anchor-time return throughout the tree. An ended
        # suffix contributes to its parent mean but has no outgoing edge.
        frontier = [root]
        for depth in range(max_depth):
            following = []
            for parent in frontier:
                baseline = fmean(returns[key] for key in parent)
                children = defaultdict(list)
                for i, t in parent:
                    if t + depth < len(actions[i]):
                        children[actions[i][t + depth]].append((i, t))
                for child in children.values():
                    delta = (fmean(returns[key] for key in child) - baseline) / (scale + EPS)
                    for i, t in child:
                        result[i][t + depth] += delta
                    if len(child) >= min_expand:
                        following.append(child)
            if not following:
                break
            frontier = following
    return result


def expansion_threshold(value):
    if int(value) < 2:
        raise argparse.ArgumentTypeError("expansion requires at least two occurrences")
    return int(value)


def main():
    parser = runtime.parser(__doc__)
    parser.add_argument("--max-depth", type=runtime.positive_int, default=8,
                        help="maximum action suffix length per anchor")
    parser.add_argument("--min-expand", type=expansion_threshold, default=2,
                        help="minimum number of occurrences to expand a parent (>=2)")
    runtime.launch(parser, advantages)
