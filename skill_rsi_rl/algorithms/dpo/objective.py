"""Preference construction and the reference-relative DPO objective."""

import math

from skill_rsi_rl.algorithms import api
from skill_rsi_rl.contracts import digest


def preference_pairs(group, min_gap=0.0):
    """Use only actions genuinely sampled by the recorded student, once per pair."""
    if not math.isfinite(min_gap) or min_gap < 0:
        raise ValueError("minimum reward gap must be finite and nonnegative")
    scores = api.frozen_sample_scores(group)
    return [(winner, loser) for winner in sorted(scores) for loser in sorted(scores)
            if scores[winner][0] - scores[loser][0] > min_gap]


def dpo_loss(policy, reference, winner, loser, beta):
    import torch
    from torch.nn import functional as F

    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("DPO beta must be finite and positive")
    margin = beta * ((policy[..., winner] - policy[..., loser])
                     - (reference[..., winner] - reference[..., loser]).detach())
    if not torch.isfinite(margin).all():
        raise ValueError("non-finite DPO margin")
    return -F.logsigmoid(margin).mean()


def score(model, prompt, options, device, temperature=1.0):
    import torch

    ids = torch.tensor([prompt], dtype=torch.long, device=device)
    candidates = torch.tensor([options], dtype=torch.long, device=device)
    from .sampling import temperature_logprobs
    return temperature_logprobs(api.option_logprobs(model, ids, torch.ones_like(ids), candidates,
                              torch.ones_like(candidates, dtype=torch.bool)), temperature)


def selection_settings(config):
    return dict(rule=config.get('preference_rule', 'replica_pairwise'),
                min_action_samples=config.get('min_action_samples', 1),
                reward_scope=config.get('reward_scope', 'sequence'),
                state_matching=config.get('state_matching', 'position_and_input'))


def online_preferences(rollouts, rewards, min_gap=0.0, *, rule='replica_pairwise', min_action_samples=1,
                       reward_scope='sequence', state_matching='position_and_input'):
    """Compare alternatives at identical pre-action states across independent replicas.

    Sequence reward labels are used only when two replicas reach the same decision
    input. States after memory or feedback diverges are never paired together.
    """
    if len(rollouts) != len(rewards) or not math.isfinite(min_gap) or min_gap < 0:
        raise ValueError("invalid online reward labels or minimum gap")
    if rule not in {'replica_pairwise', 'mean_return'}:
        raise ValueError('unknown preference rule')
    if reward_scope not in {'sequence', 'episode'} or state_matching not in {'position_and_input', 'exact_input'}:
        raise ValueError('unknown reward scope or state matching rule')
    if type(min_action_samples) is not int or min_action_samples < 1:
        raise ValueError('minimum action samples must be a positive integer')
    if rule == 'replica_pairwise' and min_action_samples != 1:
        raise ValueError('minimum action samples requires mean_return preferences')
    buckets = {}
    for replica, (row, reward) in enumerate(zip(rollouts, rewards, strict=True)):
        if not math.isfinite(reward):
            raise ValueError("non-finite sequence reward")
        episode_rewards = {(o['instance_index'], o['instance_id']): o['reward'] for o in row.get('outcomes', [])}
        seen = set()
        for position, step in enumerate(row["decisions"]):
            if len(step["options"]) < 2:
                continue
            key = digest([position if state_matching == 'position_and_input' else None,
                          step["instance_id"], step["instance_index"], step["state"],
                          step["messages"], step["options"], step["prompt_token_ids"], step["option_token_ids"]])
            if key in seen:
                continue
            seen.add(key)
            label = reward if reward_scope == 'sequence' else episode_rewards[(step['instance_index'], step['instance_id'])]
            if not math.isfinite(label):
                raise ValueError('non-finite original episode reward')
            buckets.setdefault(key, []).append((replica, label, step))
    pairs = []
    for rows in buckets.values():
        if rule == 'mean_return':
            from statistics import fmean

            actions = {}
            for replica, reward, step in rows:
                actions.setdefault(step['option_index'], []).append((replica, reward, step))
            observed = {i: (fmean(x[1] for x in samples), samples[0][2])
                        for i, samples in actions.items() if len(samples) >= min_action_samples}
            for i in sorted(observed):
                for j in sorted(observed):
                    if observed[i][0] - observed[j][0] > min_gap:
                        pairs.append((observed[i][1], observed[j][1]))
            continue
        for replica, reward, winner in rows:
            for other, lower, loser in rows:
                if (replica != other and reward - lower > min_gap
                        and winner["option_index"] != loser["option_index"]):
                    pairs.append((winner, loser))
    return pairs
