"""Explicit text-artifact access to original PAST public home fixtures only."""
import hashlib
import os
from pathlib import Path
import shutil


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def located(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('public home needs a relative artifact path')
    root = root.resolve()
    path = root / name
    if not path.resolve().is_relative_to(root):
        raise ValueError('public home artifact escapes its declared scope')
    if any(p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(root)):
        raise ValueError('public home does not follow symbolic links')
    return path


def inventory(root):
    if not root.is_dir():
        raise ValueError('public artifact directory is missing')
    result = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('public home contains a symbolic link')
        if path.is_file():
            result[path.relative_to(root).as_posix()] = digest(path)
    return result


def materialize(repository, episode, root):
    root.mkdir(parents=True, exist_ok=True)
    sources = {}
    repository = repository.resolve()
    for field in ('initial_home_fixture_dir', 'preseed_artifacts_dir'):
        if not episode[field]:
            continue
        fixture = located(repository, episode[field]).resolve(strict=True)
        sources[field] = {}
        for path in sorted(fixture.rglob('*')):
            if path.is_symlink():
                raise ValueError('original public fixture contains a symbolic link')
            if not path.is_file():
                continue
            relative = path.relative_to(fixture).as_posix()
            target = located(root, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            sources[field][relative] = digest(path)
    return sources


def apply(root, action):
    op, name = action['op'], action['path']
    path = located(root, name)
    if op == 'list':
        if not path.is_dir():
            raise ValueError('public home list requires a directory')
        return dict(op=op, path=name, files=inventory(path))
    if op == 'read':
        if not path.is_file() or path.stat().st_size > 256 * 1024:
            raise ValueError('public home read needs an existing text artifact at most 256 KiB')
        return dict(op=op, path=name, text=path.read_text(), sha256=digest(path))
    if op == 'write':
        text = action.get('text')
        if not isinstance(text, str) or len(text.encode()) > 256 * 1024:
            raise ValueError('public home write needs text at most 256 KiB')
        before = digest(path) if path.is_file() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return dict(op=op, path=name, before_sha256=before, after_sha256=digest(path))
    raise ValueError('public home supports list/read/write only')


def validate_receipts(row):
    """Reconstruct public file versions across original fresh/anchor boundaries."""
    config = row['benchmark_config']
    if config['native'].get('public_home') != 'scoped_text_v1':
        return
    state, anchors = {}, {}
    repository = Path(config['native']['repository'])
    for episode, boundary in zip(config['native']['plan'], row['history'], strict=True):
        if episode['history_mode'] == 'fresh' or not episode['persistence_allowed']:
            state = {}
        elif episode['history_mode'] == 'from_anchor':
            state = dict(anchors[episode['history_load_anchor']])
        sources = {}
        for field in ('initial_home_fixture_dir', 'preseed_artifacts_dir'):
            if episode[field]:
                fixture = located(repository, episode[field])
                sources[field] = inventory(fixture)
                state.update(sources[field])
        if boundary.get('public_fixture_sources') != sources or boundary.get('public_home_before') != state:
            raise ValueError('public home fixture or restored artifact versions differ')
        feedback = None
        for step in [s for s in row['native_interactions'] if s['instance_index'] == episode['instance_index']]:
            public = step['public']
            if public.get('public_home', {}).get('files') != sorted(state):
                raise ValueError('public home file menu differs from the available artifacts')
            if feedback is not None and public.get('tool_results') != feedback:
                raise ValueError('public artifact feedback differs from its preceding read/write receipt')
            actions = step.get('home_actions', [])
            feedback = None
            if not actions:
                continue
            if len(actions) != 1:
                raise ValueError('one public home operation per response is required')
            action, receipt = actions[0], step['public_home_receipt']
            if receipt.get('status') == 'error':
                feedback = [dict(name='public_home', result=receipt)]
                continue
            name = os.path.normpath(action['path'])
            if name.startswith('../') or name == '..' or Path(name).is_absolute():
                raise ValueError('public home receipt claims an out-of-scope operation')
            if (receipt.get('op'), receipt.get('path')) != (action['op'], action['path']):
                raise ValueError('public home receipt belongs to another operation')
            if action['op'] == 'read':
                if (receipt.get('sha256') != state.get(name)
                        or hashlib.sha256(receipt['text'].encode()).hexdigest() != state.get(name)):
                    raise ValueError('public artifact read is not the recorded file version')
            elif action['op'] == 'write':
                after = hashlib.sha256(action['text'].encode()).hexdigest()
                if receipt.get('before_sha256') != state.get(name) or receipt.get('after_sha256') != after:
                    raise ValueError('public artifact write version differs')
                state[name] = after
            elif action['op'] == 'list':
                prefix = '' if name == '.' else name.rstrip('/') + '/'
                expected = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
                if receipt.get('files') != expected:
                    raise ValueError('public artifact listing differs from its available scope')
            else:
                raise ValueError('unknown public home operation in receipt')
            feedback = [dict(name='public_home', result=receipt)]
        if boundary.get('public_home_after') != state:
            raise ValueError('public home final versions differ from recorded operations')
        if episode['history_save_anchor']:
            anchors[episode['history_save_anchor']] = dict(state)
