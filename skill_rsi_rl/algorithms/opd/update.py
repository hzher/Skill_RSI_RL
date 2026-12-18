"""One on-policy optimizer step per validated batch of memory decisions."""

import math
from types import SimpleNamespace

from ..api import option_logprobs, validate_replay_tokens
from .objective import action_loss


def checked_logprobs(model, step, device, tolerance):
    import torch

    ids = torch.tensor([step["prompt_token_ids"]], device=device)
    labels = torch.tensor([step["option_token_ids"]], device=device)
    pred = option_logprobs(model, ids, torch.ones_like(ids), labels, torch.ones_like(labels, dtype=torch.bool))[0]
    error = (pred.detach() - pred.new_tensor(step["behavior_logprobs"])).abs().max().item()
    if not math.isfinite(error) or error > tolerance:
        raise ValueError(f"frozen policy logp mismatch: {error} > {tolerance}")
    return pred, error


def update(config, model_path, parent, optimizer_state, groups, scores, destination, settings):
    import torch
    from ...train import load_model
    from ...training_artifacts import save_checkpoint

    number = settings["round"]
    device = torch.device(config["device"])
    torch.manual_seed(config["seed"] + number)
    loader = SimpleNamespace(model=model_path, init_adapter=parent, resume_from=None, dtype="auto",
                             lora_rank=config["lora_rank"], gradient_checkpointing=False)
    model, tokenizer, _ = load_model(loader, SimpleNamespace(device=device))
    model.eval()  # Match the frozen rollout service, including warm-start LoRA dropout.
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=0.0)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    optimizer.zero_grad(set_to_none=True)

    total = sum(map(len, groups))
    counts = [[sum(len(d["options"]) > 1 for d in row["decisions"]) for row in rows] for rows in groups]
    active = sum(n > 0 for group in counts for n in group)
    if not active:
        raise ValueError("no trainable memory decisions")
    stats = dict(groups=len(groups), rollouts=total, active_rollouts=active, decisions=0,
                 masked_decisions=0, loss=0.0, teacher_kl=0.0, max_logp_error=0.0,
                 projections=scores["projections"])
    refs = scores["reference_logprobs"]
    for rows, sizes, projection in zip(groups, counts, scores["projections"], strict=True):
        for row, count in zip(rows, sizes, strict=True):
            for step in row["decisions"]:
                key = step["query_id"]
                validate_replay_tokens({**step, "state_id": key}, tokenizer, vocab_size=model.config.vocab_size,
                                       max_prompt_tokens=min(config["max_prompt_tokens"],
                                                             model.config.max_position_embeddings))
                if len(step["options"]) == 1:
                    stats["masked_decisions"] += 1
                    continue
                pred, error = checked_logprobs(model, step, device, config["logp_tolerance"])
                teacher = pred.new_tensor(scores["teacher_logprobs"][key])
                reference = pred.new_tensor(refs[key]) if refs is not None else None
                loss, kl = action_loss(pred, teacher, reference, projection["coefficient"])
                # Equal weight per trainable trajectory, then per non-forced decision.
                weight = 1.0 / (active * count)
                (loss * weight).backward()
                stats["loss"] += weight * loss.detach().item()
                stats["teacher_kl"] += weight * kl.item()
                stats["max_logp_error"] = max(stats["max_logp_error"], error)
                stats["decisions"] += 1

    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if norm == 0:
        raise ValueError("no distillation gradient")
    previous = [p.detach().cpu().clone() for p in params]
    optimizer.step()
    changes = [(p.detach().cpu() - old).abs().max().item() for p, old in zip(params, previous, strict=True)]
    if not all(map(math.isfinite, changes)) or not max(changes):
        raise ValueError("no finite LoRA update")
    stats.update(grad_norm=norm, max_parameter_change=max(changes), optimizer_step=number)
    save_checkpoint(destination, model, optimizer, {**settings, "metrics": stats}, number, number)
