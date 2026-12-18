"""Group projection over sampled memory actions (arXiv:2611.30325v2, Eqs. 6–9)."""

import math
from statistics import correlation


def project(rewards, implicit, weight):
    """Map an official return and a cumulative teacher log ratio per replica to alpha."""
    if len(rewards) < 2 or len(rewards) != len(implicit):
        raise ValueError("expected at least two aligned rollouts")
    if weight < 0 or not all(math.isfinite(x) for x in [weight, *rewards, *implicit]):
        raise ValueError("invalid projection inputs")
    if min(rewards) == max(rewards):
        # Section 4.4 specifies fixed extrapolation, independent of lambda.
        return dict(branch="constant_verifier", correlation=None, coefficient=0.25)
    if min(implicit) == max(implicit):
        # No teacher variation to project onto. Use plain OPD in this case.
        return dict(branch="constant_teacher", correlation=None, coefficient=0.0)
    c = max(-1.0, min(1.0, correlation(rewards, implicit)))
    return dict(branch="correlation", correlation=c, coefficient=weight * c)
