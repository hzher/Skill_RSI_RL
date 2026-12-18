"""Shared online sampling, provenance and publication for OPD and VOPD."""

import argparse
import gc
import json
import math
import os
from pathlib import Path

from ... import online
from ...contracts import digest
from ...serve import checkpoint_identities, checkpoint_identity
from .teacher import frozen_scores, require_choices, supervision
from .update import update


def launch(name, description, project=None):
    cli = argparse.ArgumentParser(description=description, allow_abbrev=False)
    cli.add_argument("--config", required=True, type=Path, help="native online train recipe")
    cli.add_argument("--model", type=Path, default=os.getenv("SKILL_RL_MODEL") or os.getenv("SKILL_RSI_MODEL"))
    cli.add_argument("--adapter", type=Path, help="initial student LoRA, also frozen in the VOPD reference")
    cli.add_argument("--teacher", type=Path, required=True, help="local, frozen causal LM")
    cli.add_argument("--teacher-adapter", type=Path, help="optional frozen teacher LoRA")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--rounds", type=int, default=2, help="total rounds including committed rounds")
    cli.add_argument("--group-size", type=int, help="override recipe replica count")
    cli.add_argument("--device", help="override recipe device for sequential sampling, scoring and training")
    cli.add_argument("--bench-python", type=Path)
    if project:
        cli.add_argument("--verifier-weight", type=float, default=0.5, help="lambda for nonconstant groups")
    args = cli.parse_args()
    if not args.model:
        cli.error("supply --model or set SKILL_RL_MODEL")
    if args.rounds < 1 or (args.group_size is not None and args.group_size < 2):
        cli.error("rounds must be positive and group size must be at least two")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        cli.error("use a single training process")
    cfg = online.configuration(args.config, args.device)
    if args.group_size is not None:
        cfg["group_size"] = args.group_size
    if project:
        if not math.isfinite(args.verifier_weight) or args.verifier_weight < 0:
            cli.error("verifier weight must be finite and nonnegative")
        cfg["verifier_weight"] = args.verifier_weight
    cfg.update(algorithm=name, algorithm_version=1, require_group_signal=False)
    bench = args.bench_python or Path(cfg.get("bench_python", online.PROJECT / ".venv-bench/bin/python"))
    if not bench.expanduser().is_file():
        cli.error(f"missing benchmark interpreter: {bench}")
    run(cfg, args, bench.expanduser().absolute(), project)


def manifest(cfg, base, initial, teacher):
    from ...harnesses.native_spec import benchmark_commit
    from ...training_artifacts import file_sha256

    root = online.PROJECT / "skill_rsi_rl"
    paths = {root / f"{name}.py" for name in (
        "online", "train", "serve", "training_artifacts", "rollout_batch", "contracts",
        "poker_split", "sources", "skill_rsi_bridge", "collection_status", "algorithms/api/__init__")}
    paths.update(p for p in (root / "harnesses").rglob("*") if p.suffix in {".py", ".mjs", ".json"})
    for folder in {"opd", cfg["algorithm"]}:
        paths.update(p for p in (root / "algorithms" / folder).glob("*.py")
                     if not p.name.startswith("test_") and p.name != "smoke.py")
    kind = cfg["benchmark"].get("kind", "clbench")
    commit = benchmark_commit(cfg["benchmark"])
    return dict(schema_version=1, mode="online", algorithm=cfg["algorithm"], algorithm_version=cfg["algorithm_version"],
                config={k: v for k, v in cfg.items() if k != "bench_python"}, backend="native",
                sources={str(p.relative_to(root)): file_sha256(p) for p in sorted(paths)},
                source_lock_sha256=file_sha256(online.PROJECT / "sources.lock.json"),
                base_policy_id=base, initial_policy_id=initial, teacher_policy_id=teacher,
                reference_policy_id=initial if cfg["algorithm"] == "vopd" else None,
                benchmark_commit=commit, benchmark_kind=kind, clbench_commit=commit if kind == "clbench" else None)


def release():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run(cfg, args, bench, project):
    import torch
    from ...training_artifacts import _write_run_json, file_sha256, load_training_state, lock_output

    model, output = args.model.resolve(strict=True), args.output.resolve()
    base, parent_id = checkpoint_identities(model, args.adapter)
    teacher_id = checkpoint_identity(args.teacher, args.teacher_adapter)
    if teacher_id == parent_id:
        raise ValueError("teacher and initial student are identical")
    meta = manifest(cfg, base, parent_id, teacher_id)
    identity, commit = digest(meta), meta["benchmark_commit"]
    parent, optimizer = args.adapter, None
    with lock_output(output):
        path = output / "manifest.json"
        if path.exists() and online.read(path) != meta:
            raise ValueError("output belongs to a different online experiment")
        if not path.exists():
            _write_run_json(path, meta)
        for number in range(1, args.rounds + 1):
            rd = output / f"round-{number:04d}"
            rd.mkdir(exist_ok=True)
            batch, evidence = rd / "batch.json", rd / "supervision.json"
            checkpoint, result = rd / "checkpoint", rd / "result.json"
            if ((result.exists() and not checkpoint.is_dir()) or
                    (checkpoint.exists() and not (batch.is_file() and evidence.is_file()))):
                raise ValueError("incomplete committed round")
            if not batch.is_file():
                with online.policy_service(cfg, model, parent, parent_id) as endpoint:
                    online.collect(cfg, rd, number, parent_id, endpoint, bench, identity, commit,
                                   eligibility=require_choices)
                release()
            groups = online.load_batch(batch, identity, parent_id, number, cfg, commit)
            settings = dict(identity=identity, algorithm=cfg["algorithm"], algorithm_version=cfg["algorithm_version"],
                            round=number, parent_policy_id=parent_id, base_checkpoint_id=base,
                            teacher_policy_id=teacher_id, reference_policy_id=meta["reference_policy_id"],
                            batch_sha256=file_sha256(batch))
            if not checkpoint.exists():
                teacher = frozen_scores(args.teacher, args.teacher_adapter, cfg, groups)
                release()
                reference = None
                if project:
                    reference = frozen_scores(model, args.adapter, cfg, groups)
                    release()
                scores = supervision(cfg, groups, parent_id, teacher, reference, project)
                _write_run_json(evidence, {**settings, **scores})
                settings["supervision_sha256"] = file_sha256(evidence)
                update(cfg, model, parent, optimizer, groups, scores, checkpoint, settings)
                release()
            else:
                settings["supervision_sha256"] = file_sha256(evidence)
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
