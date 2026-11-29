"""Versioned dependency repair in an owned copy of the public build context."""
import hashlib
import json
from pathlib import Path
import shutil


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def web_libatomic_environment(source, destination):
    source, destination = Path(source).resolve(strict=True), Path(destination)
    dockerfile = source / 'Dockerfile'
    original = dockerfile.read_text()
    anchor = 'apt-get install -y --no-install-recommends'
    if ('FROM python:3.12-slim\n' not in original or 'playwright install --with-deps chromium' not in original
            or original.count(anchor) != 1 or 'libatomic1' in original):
        raise ValueError('libatomic repair does not match this original Web build context')
    files = {}
    for path in sorted(source.rglob('*')):
        if path.is_symlink():
            raise ValueError('Web context repair does not follow symbolic links')
        if path.is_file():
            files[str(path.relative_to(source))] = file_digest(path)
    shutil.copytree(source, destination)
    repaired = destination / 'Dockerfile'
    repaired.chmod(repaired.stat().st_mode | 0o200)
    repaired.write_text(original.replace(anchor, anchor + ' libatomic1'))
    after = {name: file_digest(destination / name) for name in files}
    if [name for name in files if files[name] != after[name]] != ['Dockerfile']:
        raise ValueError('dependency repair changed another public context file')
    record = dict(patch='web_libatomic_v1', original_context=str(source), owned_context=str(destination),
                  original_files=files, repaired_files=after,
                  purpose='satisfy Playwright Node libatomic.so.1; original task and grader remain unchanged')
    with (destination.parent / (destination.name + '-repair.json')).open('x') as stream:
        json.dump(record, stream, indent=2)
    return destination
