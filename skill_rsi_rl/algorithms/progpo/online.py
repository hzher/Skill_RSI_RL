"""ProGPO with exact observation histories and reliability-weighted potentials."""

from collections import defaultdict
from math import fsum
from statistics import fmean, variance

from ..gigpo import runtime
from ..gigpo.credit import EPS, group_steps, prefix_groups, standardized


def fuse(estimates, pooled_variance):
    """Paper equations 7–8. Each estimate is (mean, effective count, variance)."""
    weighted = []
    for mean, n, var in estimates:
        shrunk = ((n - 1) * var + 2 * pooled_variance) / (n + 1)
        weighted.append((mean, n / (shrunk + EPS)))
    cap = 20 * min(w for _, w in weighted)
    return fsum(v * min(w, cap) for v, w in weighted) / fsum(min(w, cap) for _, w in weighted)


def neighbors(rows, states, returns, sparse, encode, count):
    """Retrieve within one frozen task group, never mixing peers into the direct comparison."""
    import torch

    keys = list(returns)
    embeddings = {}
    for i, t in keys:
        state = states[i][t]
        if state not in embeddings:
            embeddings[state] = encode(rows[i]["decisions"][t])
    vectors = torch.stack([embeddings[states[i][t]] for i, t in keys]).double()
    vectors = torch.nn.functional.normalize(vectors, dim=1)
    for group in sparse:
        i, t = group[0]
        excluded = set(group)
        candidates = [j for j, key in enumerate(keys) if key not in excluded]
        if not candidates:
            continue
        scores = vectors[candidates] @ vectors[keys.index((i, t))]
        top = scores.argsort(descending=True, stable=True)[:count]
        weights = (scores[top] / 0.07).softmax(0).tolist()
        values = [returns[keys[candidates[j]]] for j in top.tolist()]
        mean = fsum(w * v for w, v in zip(weights, values, strict=True))
        squares = fsum(w * w for w in weights)
        scatter = fsum(w * (v - mean) ** 2 for v, w in zip(values, weights, strict=True))
        var = scatter / (1 - squares) if squares < 1 else 0.0
        yield group, (mean, 1 / squares, var)


def advantages(rows, rewards, *, gamma, history_depth, transition_weight, fallback_weight,
               min_support, semantic_neighbors, encode=None):
    states, returns = group_steps(rows, rewards, gamma)
    pooled = variance(returns.values())
    evidence, mass = defaultdict(float), defaultdict(float)
    estimates = defaultdict(list)
    sparse = []
    for depth in range(1, min(history_depth, max(map(len, states))) + 1):
        for group in prefix_groups(states, depth):
            if depth == 1 and len(group) < min_support:
                sparse.append(group)
            values = [returns[key] for key in group]
            var = variance(values) if len(values) > 1 else 0.0
            estimate = fmean(values), len(values), var
            for key, z in zip(group, standardized(values), strict=True):
                estimates[key].append(estimate)
                if var > 0:
                    evidence[key] += (depth + 1) * z
                    mass[key] += depth + 1
    if sparse and transition_weight:
        for group, estimate in neighbors(rows, states, returns, sparse, encode, semantic_neighbors):
            for key in group:
                estimates[key].append(estimate)
    potential = {key: fuse(parts, pooled) for key, parts in estimates.items()}
    result = []
    for i, history in enumerate(states):
        credit = []
        for t in range(len(history)):
            peer = evidence[i, t] / mass[i, t] if mass[i, t] else 0.0
            # There is no recorded next decision state after the last action.
            transition = 0.0
            if t + 1 < len(history):
                transition = gamma * potential[i, t + 1] - potential[i, t]
            gate = fallback_weight if abs(peer) > EPS else 1.0
            credit.append(peer + transition_weight * gate * transition)
        result.append(credit)
    return result


def main():
    parser = runtime.parser(__doc__)
    parser.add_argument("--history-depth", type=runtime.positive_int, default=3)
    parser.add_argument("--transition-weight", type=runtime.nonnegative, default=0.5)
    parser.add_argument("--fallback-weight", type=runtime.unit_interval, default=0.3,
                        help="fraction of transition credit retained when peer evidence exists")
    parser.add_argument("--min-support", type=runtime.nonnegative_int, default=3,
                        help="semantic expansion threshold for one-observation groups (0 disables)")
    parser.add_argument("--semantic-neighbors", type=runtime.positive_int, default=5)
    runtime.launch(parser, advantages)
