"""Materialize frozen option distributions without keeping multiple LMs on device."""

import math

from ...collection_status import NoPreferenceSignal
from ...rollout_batch import check_group
from ...serve import QwenPolicy


def require_choices(rows, rewards):
    if not any(len(step["options"]) > 1 for row in rows for step in row["decisions"]):
        raise NoPreferenceSignal("no non-forced memory decisions", code="forced_actions", scores=rewards)


def frozen_scores(model, adapter, config, groups):
    """Score the actual pre-action prompt. Never include the chosen action or future outcome."""
    policy = QwenPolicy(model, adapter, config["device"], config["max_prompt_tokens"])
    policy.model.requires_grad_(False)
    result = {}
    cache = {}
    for rows in groups:
        for row in rows:
            for step in row["decisions"]:
                key = step["query_id"]
                if key in result:
                    raise ValueError("duplicate query ID across groups")
                prompt, labels = policy.action_tokens(step["messages"], step["options"])
                if prompt != step["prompt_token_ids"] or labels != step["option_token_ids"]:
                    raise ValueError("frozen tokenizer differs from sampled prompt or action labels")
                inputs = tuple(prompt), tuple(labels)
                if inputs not in cache:
                    cache[inputs] = ([0.0] if len(labels) == 1 else
                                     policy._option_logprobs(prompt, labels).tolist())
                result[key] = cache[inputs]
    return result


def supervision(config, groups, parent_id, teacher, reference, project):
    """Retain action-level evidence for replaying the projection without loading a model."""
    records = []
    for rows in groups:
        rewards = check_group(rows, parent_id, config["group_size"], require_signal=False)
        require_choices(rows, rewards)
        if project is None:
            records.append(dict(branch="opd", coefficient=0.0, correlation=None))
            continue
        implicit = []
        for row in rows:
            terms = []
            for step in row["decisions"]:
                key, action = step["query_id"], step["option_index"]
                terms.append(teacher[key][action] - reference[key][action])
            implicit.append(math.fsum(terms))
        projection = project(rewards, implicit, config["verifier_weight"])
        records.append(dict(**projection, rewards=rewards, implicit_rewards=implicit))
    return dict(teacher_logprobs=teacher, reference_logprobs=reference, projections=records)
