"""Repeated DPO epochs over a sealed batch of real student decisions and rewards."""
import gc
import math
from pathlib import Path
import random

from skill_rsi_rl.algorithms import api
from skill_rsi_rl.contracts import digest
from skill_rsi_rl.online import load_batch, read
from skill_rsi_rl.rollout_batch import check_group
from skill_rsi_rl.serve import checkpoint_identities, checkpoint_identity
from skill_rsi_rl.training_artifacts import (
    TrainingProgress, append_record, file_sha256, initialize_run, lock_output, save_checkpoint,
)
from .objective import dpo_loss, online_preferences, score, selection_settings
from .offline import load_policy, single_process
from .continuation import optimizer_handoff


def read_snapshot(run, number, min_gap, *, rule='replica_pairwise', min_action_samples=1):
    """Use the existing sealed format without inventing fixed per-action rewards.

    Different replicas can obtain different returns for the same action. Retain
    those individual comparisons; do not relabel them as deterministic scores.
    """
    if type(number) is not int or number < 1:
        raise ValueError('native round must be a positive integer')
    run = run.expanduser().resolve(strict=True)
    manifest_path = run / 'manifest.json'
    manifest = read(manifest_path)
    if (manifest.get('schema_version') != 1 or manifest.get('algorithm') != 'dpo'
            or manifest.get('mode') != 'online' or manifest['config'].get('split') != 'train'
            or manifest['config']['benchmark'].get('split') != 'train'):
        raise ValueError('native offline DPO requires a sealed online DPO training snapshot')
    path = run / f'round-{number:04d}' / 'batch.json'
    batch = read(path)
    parent = batch['parent_policy_id']
    # load_batch checks every rollout hash, split, policy, seed, applied action,
    # official scoring window and native memory boundary before returning data.
    groups = load_batch(path, digest(manifest), parent, number, manifest['config'], manifest['benchmark_commit'])
    examples = []
    selection = {**selection_settings(manifest['config']), 'rule': rule, 'min_action_samples': min_action_samples}
    for group in groups:
        rewards = check_group(group, parent, manifest['config']['group_size'],
                              require_signal=manifest['config'].get('require_group_signal', True))
        examples.extend(online_preferences(group, rewards, min_gap, **selection))
    if not examples:
        raise ValueError('no same-state preference pair of distinct sampled actions')
    provenance = dict(source_manifest_sha256=file_sha256(manifest_path), batch_sha256=file_sha256(path),
                      source_round=number, source_identity=digest(manifest), behavior_checkpoint_id=parent,
                      benchmark_commit=manifest['benchmark_commit'], source_base_policy_id=manifest['base_policy_id'])
    return manifest, groups, examples, provenance


def validate_behavior(model, tokenizer, groups, device, max_tokens, tolerance, temperature=1.0):
    """Authenticate every logged student probability before the first update."""
    import torch

    maximum = 0.0
    for group in groups:
        for row in group:
            for step in row['decisions']:
                api.validate_replay_tokens({**step, 'state_id': step['query_id']}, tokenizer,
                    vocab_size=model.config.vocab_size,
                    max_prompt_tokens=min(max_tokens, model.config.max_position_embeddings))
                with torch.no_grad():
                    pred = score(model, step['prompt_token_ids'], step['option_token_ids'], device, temperature)
                error = (pred[0] - pred.new_tensor(step['behavior_logprobs'])).abs().max().item()
                if not math.isfinite(error) or error > tolerance:
                    raise ValueError(f'frozen behavior logp mismatch: {error} > {tolerance}')
                maximum = max(maximum, error)
    return maximum


def train(args):
    import torch

    single_process()
    if min(args.epochs, args.lora_rank, args.max_prompt_tokens) < 1:
        raise ValueError('epochs, LoRA rank and token limit must be positive')
    if any(not math.isfinite(x) or x <= 0 for x in (args.learning_rate, args.beta)):
        raise ValueError('learning rate and beta must be finite and positive')
    if not math.isfinite(args.min_reward_gap) or args.min_reward_gap < 0:
        raise ValueError('minimum reward gap must be finite and nonnegative')
    selection = dict(rule=getattr(args, 'preference_rule', 'replica_pairwise'),
                     min_action_samples=getattr(args, 'min_action_samples', 1))
    manifest, groups, pairs, provenance = read_snapshot(args.native_run, args.native_round, args.min_reward_gap, **selection)
    base_id, initial_id = checkpoint_identities(args.model, args.init_adapter)
    if base_id != provenance['source_base_policy_id']:
        raise ValueError('training base differs from native behavior base')
    behavior_adapter = getattr(args, 'behavior_adapter', None)
    if behavior_adapter is None and provenance['behavior_checkpoint_id'] != base_id:
        behavior_adapter = args.native_run.expanduser().resolve() / f'round-{args.native_round - 1:04d}' / 'checkpoint'
    if checkpoint_identity(args.model, behavior_adapter) != provenance['behavior_checkpoint_id']:
        raise ValueError('native behavior checkpoint is missing or changed')
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device)
    config = manifest['config']
    temperature = config.get('sampling_temperature', 1.0)
    optimizer_state, step_offset, handoff = optimizer_handoff(
        getattr(args, 'optimizer_checkpoint', None), args.init_adapter, base_id)
    settings = dict(algorithm='dpo', algorithm_version=2, mode='offline',
        data_protocol='sealed_native_student_comparisons_v1',
        preference_source='same_state_sampled_actions_' + config.get('reward_scope', 'sequence') + '_rewards',
        reference_policy_id=base_id, initial_policy_id=initial_id, base_checkpoint_id=base_id,
        learning_rate=args.learning_rate, beta=args.beta, epochs=args.epochs, seed=args.seed,
        lora_rank=args.lora_rank, min_reward_gap=args.min_reward_gap, max_prompt_tokens=args.max_prompt_tokens,
        logp_tolerance=config['logp_tolerance'], sources={p.name: file_sha256(p) for p in
            (Path(__file__), *(Path(__file__).with_name(name) for name in
                ('objective.py', 'offline.py', 'sampling.py', 'continuation.py')))},
        preference_rule=selection['rule'], min_action_samples=selection['min_action_samples'],
        sampling_temperature=temperature,
        reward_scope=config.get('reward_scope', 'sequence'),
        state_matching=config.get('state_matching', 'position_and_input'),
        **provenance, **handoff)
    with lock_output(args.output):
        if any(p.name != '.train.lock' for p in args.output.iterdir()):
            raise ValueError('choose an empty output directory for each offline DPO run')
        torch.manual_seed(args.seed)
        model, tokenizer, _ = load_policy(args.model, args.init_adapter, device, args.lora_rank)
        model.eval()
        if initial_id == provenance['behavior_checkpoint_id']:
            error = validate_behavior(model, tokenizer, groups, device, args.max_prompt_tokens, config['logp_tolerance'], temperature)
        else:
            # Off-policy initialization can differ from the recorded behavior.
            # Validate against the behavior weights, never against the changing learner.
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            behavior, tokenizer, _ = load_policy(args.model, behavior_adapter, device, args.lora_rank)
            behavior.eval()
            error = validate_behavior(behavior, tokenizer, groups, device, args.max_prompt_tokens, config['logp_tolerance'], temperature)
            del behavior
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            torch.manual_seed(args.seed)
            model, tokenizer, _ = load_policy(args.model, args.init_adapter, device, args.lora_rank)
            model.eval()
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, weight_decay=0.0)
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            for group in optimizer.param_groups:
                group['lr'] = args.learning_rate
        metrics_path = initialize_run(args.output, dict(settings=settings, preference_pairs=len(pairs),
            rollouts=sum(map(len, groups)), max_behavior_logp_error=error), TrainingProgress(), args.epochs)
        step = step_offset
        for epoch in range(1, args.epochs + 1):
            order = list(range(len(pairs)))
            random.Random(args.seed + epoch).shuffle(order)
            loss_sum, norm_sum, delta_max = 0.0, 0.0, 0.0
            for index in order:
                winner, loser = pairs[index]
                prompt, options = winner['prompt_token_ids'], winner['option_token_ids']
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad(), model.disable_adapter():
                    reference = score(model, prompt, options, device, temperature)
                policy = score(model, prompt, options, device, temperature)
                loss = dpo_loss(policy, reference, winner['option_index'], loser['option_index'], args.beta)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True).item()
                if norm == 0:
                    raise ValueError('DPO preference pair produced no gradient')
                before = [p.detach().cpu().clone() for p in parameters]
                optimizer.step()
                delta = max((p.detach().cpu() - b).abs().max().item() for p, b in zip(parameters, before, strict=True))
                if not math.isfinite(delta) or delta <= 0:
                    raise ValueError('optimizer failed to produce a finite LoRA update')
                loss_sum += loss.detach().item()
                norm_sum += norm
                delta_max = max(delta_max, delta)
                step += 1
            # Dataset hashes are rechecked; epochs never invoke a harness or resample.
            _, _, _, current = read_snapshot(args.native_run, args.native_round, args.min_reward_gap, **selection)
            if current != provenance:
                raise ValueError('native training snapshot changed during offline optimization')
            metrics = dict(epoch=epoch, step=step, loss=loss_sum / len(pairs), preference_pairs=len(pairs),
                           mean_grad_norm=norm_sum / len(pairs), max_parameter_change=delta_max,
                           max_behavior_logp_error=error, batch_sha256=provenance['batch_sha256'])
            save_checkpoint(args.output / f'checkpoint-{epoch:04d}', model, optimizer,
                            {**settings, 'metrics': metrics}, epoch, step)
            metrics['policy_id'] = checkpoint_identity(args.model, args.output / f'checkpoint-{epoch:04d}')
            append_record(metrics_path, metrics)
    return settings
