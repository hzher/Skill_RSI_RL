"""Verify a DPO optimizer handoff when a curriculum moves to another task."""
from pathlib import Path


def optimizer_handoff(checkpoint, initial_adapter, base_id):
    if checkpoint is None:
        return None, 0, {}
    import torch
    from skill_rsi_rl.training_artifacts import file_sha256

    if initial_adapter is None:
        raise ValueError('optimizer continuation requires its matching initial adapter')
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    initial_adapter = Path(initial_adapter).expanduser().resolve(strict=True)
    state_path = checkpoint / 'training_state.pt'
    before = file_sha256(state_path)
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if before != file_sha256(state_path):
        raise ValueError('optimizer checkpoint changed while loading')
    settings = state.get('settings', {})
    if settings.get('algorithm') != 'dpo' or settings.get('base_checkpoint_id') != base_id:
        raise ValueError('optimizer handoff belongs to another algorithm or base')
    hashes = state.get('adapter_sha256')
    names = ('adapter_config.json', 'adapter_model.safetensors')
    if not isinstance(hashes, dict) or any(
            file_sha256(root / name) != hashes.get(name)
            for root in (checkpoint, initial_adapter) for name in names):
        raise ValueError('optimizer state does not match the initial adapter')
    step, optimizer = state.get('step'), state.get('optimizer')
    if type(step) is not int or step < 1 or not isinstance(optimizer, dict):
        raise ValueError('optimizer handoff has no valid completed step')
    observed = []
    for value in optimizer.get('state', {}).values():
        count = value.get('step')
        if count is None:
            raise ValueError('DPO Adam state is missing its step')
        observed.append(float(count))
    if not observed or any(count != step for count in observed):
        raise ValueError('Adam step differs from the published training progress')
    return optimizer, step, dict(initial_optimizer_checkpoint_sha256=before,
                                initial_optimizer_step=step, initial_optimizer_adapter_sha256=hashes)
