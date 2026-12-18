"""Online lifecycle for finite-action group estimators. No trainer globals are replaced."""

import argparse
import gc
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

from ... import online
from ...contracts import digest
from ...rollout_batch import check_group
from ..api import option_logprobs, validate_replay_tokens


def positive_int(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def nonnegative_int(value):
    if int(value) < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return int(value)


def nonnegative(value):
    if not math.isfinite(float(value)) or float(value) < 0:
        raise argparse.ArgumentTypeError("expected a finite nonnegative number")
    return float(value)


def unit_interval(value):
    if not 0 <= float(value) <= 1:
        raise argparse.ArgumentTypeError("expected a number in [0, 1]")
    return float(value)


def parser(description):
    cli = argparse.ArgumentParser(description=description, allow_abbrev=False,
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    cli.add_argument("--config", required=True, type=Path, help="native online training recipe")
    cli.add_argument("--model", type=Path, default=os.getenv("SKILL_RL_MODEL") or os.getenv("SKILL_RSI_MODEL"))
    cli.add_argument("--adapter", type=Path, help="initial LoRA, with a fresh optimizer")
    cli.add_argument("--output", type=Path, required=True, help="new or matching online experiment")
    cli.add_argument("--rounds", type=positive_int, default=2, help="total rounds including committed rounds")
    cli.add_argument("--device", help="override recipe device")
    cli.add_argument("--bench-python", type=Path, help="native harness interpreter")
    cli.add_argument("--backend", choices=("easyr1", "native"), default="easyr1", help="clipped loss and full KL")
    cli.add_argument("--gamma", type=unit_interval, default=0.95, help="discount per memory decision")
    return cli


def launch(cli, estimator):
    args = cli.parse_args()
    if not args.model:
        cli.error("supply --model or set SKILL_RL_MODEL")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        cli.error("online optimization supports one training process")
    config = online.configuration(args.config, args.device)
    bench = args.bench_python or Path(config.get("bench_python", online.PROJECT / ".venv-bench/bin/python"))
    params = {k: v for k, v in vars(args).items() if k not in {
        "model", "adapter", "config", "output", "rounds", "device", "bench_python", "backend"}}
    config.update(algorithm=estimator.__module__.split(".")[-2], algorithm_version=1,
                  estimator=params, backend=args.backend)
    run(config, args.model.expanduser().resolve(strict=True), args.adapter, args.output.resolve(),
        args.rounds, bench.expanduser().absolute(), estimator)


def weighted_steps(rows, advantages, total):
    for row, values in zip(rows, advantages, strict=True):
        steps = row["decisions"]
        count = sum(len(d["options"]) > 1 for d in steps)
        for step, value in zip(steps, values, strict=True):
            if len(step["options"]) > 1:
                yield step, value, 1.0 / (total * count)


def decision_loss(model, step, advantage, config, device, group_losses):
    import torch

    prompt = torch.tensor([step["prompt_token_ids"]], device=device)
    labels = torch.tensor([step["option_token_ids"]], device=device)
    support = torch.ones_like(labels, dtype=torch.bool)
    inputs = prompt, torch.ones_like(prompt), labels, support
    with torch.no_grad(), model.disable_adapter():
        reference = option_logprobs(model, *inputs)
    policy = option_logprobs(model, *inputs)
    old = policy.new_tensor([step["behavior_logprobs"]])
    error = (policy.detach() - old).abs().max().item()
    if not math.isfinite(error) or error > config["logp_tolerance"]:
        raise ValueError(f"frozen policy logp mismatch: {error}")
    action = torch.tensor([[step["option_index"]]], device=device)
    loss, kl, _ = group_losses(policy, old, reference, support, action, policy.new_tensor([[advantage]]),
                               torch.ones_like(action, dtype=torch.bool), config["clip_ratio"],
                               config["clip_ratio"], config["beta"])
    if not torch.isfinite(loss).all():
        raise ValueError("non-finite group objective")
    return loss.mean(), kl.mean().detach().item(), error


def update(config, model_path, parent, optimizer_state, groups, destination, settings, estimator):
    import torch
    from ...train import load_model
    from ...training_artifacts import save_checkpoint

    if config["backend"] == "easyr1":
        from ...easyr1_backend import group_losses
    else:
        from ...train import group_losses

    number = settings["round"]
    device = torch.device(config["device"])
    torch.manual_seed(config["seed"] + number)
    loader = SimpleNamespace(model=model_path, init_adapter=parent, resume_from=None, dtype="auto",
                             lora_rank=config["lora_rank"], gradient_checkpointing=False)
    model, tokenizer, _ = load_model(loader, SimpleNamespace(device=device))
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config["learning_rate"], weight_decay=0.0)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    optimizer.zero_grad(set_to_none=True)

    @torch.no_grad()
    def encode(step):
        # The last prompt token precedes the sampled label. Never include future observations.
        ids = torch.tensor([step["prompt_token_ids"]], device=device)
        hidden = model.get_base_model().base_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                                   use_cache=False, return_dict=True).last_hidden_state
        return hidden[0, -1].float().cpu().clone()

    total = sum(map(len, groups))
    stats = dict(groups=len(groups), rollouts=total, decisions=0, masked_decisions=0,
                 loss=0.0, reference_kl=0.0, max_logp_error=0.0, mean_abs_advantage=0.0)
    for rows in groups:
        scores = check_group(rows, settings["parent_policy_id"], config["group_size"])
        for row in rows:
            for step in row["decisions"]:
                validate_replay_tokens({**step, "state_id": step["query_id"]}, tokenizer,
                                       vocab_size=model.config.vocab_size,
                                       max_prompt_tokens=min(config["max_prompt_tokens"],
                                                             model.config.max_position_embeddings))
                stats["masked_decisions"] += int(len(step["options"]) == 1)
        values = estimator(rows, scores, encode=encode, **config["estimator"])
        for step, value, weight in weighted_steps(rows, values, total):
            loss, kl, error = decision_loss(model, step, value, config, device, group_losses)
            (loss * weight).backward()
            stats["loss"] += weight * loss.detach().item()
            stats["reference_kl"] += weight * kl
            stats["mean_abs_advantage"] += weight * abs(value)
            stats["max_logp_error"] = max(stats["max_logp_error"], error)
            stats["decisions"] += 1
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
    if norm == 0 or stats["mean_abs_advantage"] == 0:
        raise ValueError("no learning signal for this batch")
    previous = [p.detach().cpu().clone() for p in params]
    optimizer.step()
    changes = [(p.detach().cpu() - old).abs().max().item() for p, old in zip(params, previous, strict=True)]
    if not all(map(math.isfinite, changes)) or not max(changes):
        raise ValueError("no finite LoRA update")
    stats.update(grad_norm=norm, max_parameter_change=max(changes), optimizer_step=number)
    save_checkpoint(destination, model, optimizer, {**settings, "metrics": stats}, number, number)


def benchmark_revision(benchmark):
    if benchmark.get("kind", "clbench") == "clbench":
        from ...sources import verify_source
        return verify_source("clbench")[1]
    from ...harnesses.native_spec import benchmark_commit
    return benchmark_commit(benchmark)


def manifest(config, base_id, parent_id):
    from ...training_artifacts import file_sha256

    backend = {"name": config["backend"]}
    if config["backend"] == "easyr1":
        from ...easyr1_backend import backend_provenance
        backend = backend_provenance()
        backend.pop("checkout")
    root = Path(__file__).resolve().parents[2]
    paths = {root / name for name in ("online.py", "train.py", "serve.py", "training_artifacts.py",
             "rollout_batch.py", "contracts.py", "poker_split.py", "replay_objective.py", "sources.py",
             "algorithms/api/__init__.py", "algorithms/gigpo/credit.py", "algorithms/gigpo/runtime.py")}
    paths.add(root / "algorithms" / config["algorithm"] / "online.py")
    paths.update(root / name for name in ("collection_status.py", "skill_rsi_bridge.py") if (root / name).is_file())
    paths.update(p for p in (root / "harnesses").rglob("*") if p.suffix in {".py", ".json", ".mjs"})
    sources = {str(p.relative_to(root)): file_sha256(p) for p in sorted(paths)}
    commit = benchmark_revision(config["benchmark"])
    kind = config["benchmark"].get("kind", "clbench")
    return dict(schema_version=1, mode="online", algorithm=config["algorithm"], algorithm_version=config["algorithm_version"],
                config={k: v for k, v in config.items() if k != "bench_python"}, sources=sources,
                source_lock_sha256=file_sha256(online.PROJECT / "sources.lock.json"),
                base_policy_id=base_id, reference_policy_id=base_id, initial_policy_id=parent_id, backend=backend,
                benchmark_commit=commit, benchmark_kind=kind, clbench_commit=commit if kind == "clbench" else None)


def run(config, model, initial, output, rounds, bench_python, estimator):
    import torch
    from ...serve import checkpoint_identities, checkpoint_identity
    from ...training_artifacts import _write_run_json, file_sha256, load_training_state, lock_output

    if not bench_python.is_file():
        raise FileNotFoundError(f"benchmark interpreter missing: {bench_python}")
    base_id, parent_id = checkpoint_identities(model, initial)
    metadata = manifest(config, base_id, parent_id)
    identity, commit = digest(metadata), metadata["benchmark_commit"]
    parent, optimizer = initial, None
    with lock_output(output):
        path = output / "manifest.json"
        if path.exists() and online.read(path) != metadata:
            raise ValueError("output belongs to a different online experiment")
        if not path.exists():
            _write_run_json(path, metadata)
        for number in range(1, rounds + 1):
            rd = output / f"round-{number:04d}"
            rd.mkdir(exist_ok=True)
            batch, checkpoint, result = rd / "batch.json", rd / "checkpoint", rd / "result.json"
            if (result.exists() and not checkpoint.is_dir()) or (checkpoint.exists() and not batch.is_file()):
                raise ValueError("incomplete committed round")
            if not batch.is_file():
                with online.policy_service(config, model, parent, parent_id) as endpoint:
                    online.collect(config, rd, number, parent_id, endpoint, bench_python, identity, commit)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            groups = online.load_batch(batch, identity, parent_id, number, config, commit)
            settings = dict(identity=identity, algorithm=config["algorithm"], algorithm_version=config["algorithm_version"],
                            round=number, parent_policy_id=parent_id, base_checkpoint_id=base_id,
                            batch_sha256=file_sha256(batch))
            if not checkpoint.exists():
                update(config, model, parent, optimizer, groups, checkpoint, settings, estimator)
            state = checkpoint / "training_state.pt"
            metrics = torch.load(state, map_location="cpu", weights_only=True)["settings"]["metrics"]
            progress = load_training_state(checkpoint, {**settings, "metrics": metrics}, epochs=None)
            if (progress.next_epoch, progress.step, metrics["optimizer_step"]) != (number,) * 3:
                raise ValueError("checkpoint step differs from round")
            policy_id = checkpoint_identity(model, checkpoint)
            if policy_id == parent_id:
                raise ValueError("checkpoint did not change policy identity")
            receipt = dict(**settings, metrics=metrics, policy_id=policy_id, checkpoint="checkpoint",
                           training_state_sha256=file_sha256(state))
            if result.exists() and online.read(result) != receipt:
                raise ValueError("published round no longer matches its batch or weights")
            if not result.exists():
                _write_run_json(result, receipt)
            print(json.dumps(receipt), flush=True)
            parent, parent_id, optimizer = checkpoint, policy_id, progress.optimizer
