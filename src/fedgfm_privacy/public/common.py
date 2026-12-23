"""Small filesystem helpers shared by the public command-line workflow."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

# This release is intended to be installed editable from a GitHub checkout.
# Raw data, weights and experiment outputs must live OUTSIDE that checkout.
REPOSITORY = Path(__file__).resolve().parents[3]
if not (REPOSITORY/'configs/models.json').is_file():
    REPOSITORY=Path(__file__).resolve().parents[1]/'_assets'


def load(path):
    """Read a JSON document without silently substituting missing defaults."""
    return json.loads(Path(path).read_text())


def defense_methods(methods=None):
    """Validate a nonempty defense subset and keep the published method order."""
    supported = load(REPOSITORY / 'configs/protocol.json')['primary_methods']
    if methods is None:
        return list(supported)
    if not isinstance(methods, (list, tuple)) or not methods:
        raise ValueError('Choose at least one defense from: ' + ', '.join(supported))
    if any(not isinstance(method, str) or method not in supported for method in methods):
        raise ValueError('Unknown defense; choose from: ' + ', '.join(supported))
    if len(set(methods)) != len(methods):
        raise ValueError('Each defense must be selected only once.')
    return [method for method in supported if method in methods]


def digest(path):
    """Hash large checkpoints in bounded memory."""
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def save(path, value, *, frozen=False):
    """Atomically replace a progress file, or verify an immutable decision."""
    path = Path(path)
    if frozen and path.exists():
        if load(path) != value:
            raise ValueError(f'Frozen artifact changed; choose a new workspace: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def checked_call(*arguments, cwd=None, env=None):
    """Run a Python child and propagate failure instead of certifying a partial stage."""
    command = [sys.executable, *map(str, arguments)]
    print('RUN', ' '.join(command), flush=True)
    child_env = dict(os.environ, PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    child_env['PYTHONPATH'] = os.pathsep.join([str(REPOSITORY / 'src'), child_env.get('PYTHONPATH', '')])
    if env:
        child_env.update(env)
    subprocess.run(command, cwd=cwd or REPOSITORY, env=child_env, check=True)


def script(name, *arguments):
    checked_call(REPOSITORY / 'scripts' / name, *arguments)


@contextlib.contextmanager
def lock(root):
    """Prevent two controllers from changing the same experiment workspace."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'controller.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another controller owns {root}') from error
        yield


def configured(workspace):
    """Resolve the frozen public settings and runtime paths."""
    workspace = Path(workspace).resolve()
    settings = load(workspace / 'experiment.json')
    paths = load(workspace / 'paths.json')
    if settings.get('model_catalog_sha256') != digest(REPOSITORY / 'configs/models.json'):
        raise ValueError('Model catalog changed after workspace initialization; use a new workspace.')
    return workspace, settings, paths


def source_hashes():
    """Bind a protocol decision to executable code, not to a mutable git label."""
    package=Path(__file__).resolve().parents[1]
    files={p for p in package.rglob('*.py') if '_assets' not in p.relative_to(package).parts}
    files.update(p for parent in ('scripts','runtime','configs')
                 for p in (REPOSITORY/parent).rglob('*') if p.is_file() and p.suffix in {'.py','.json'})
    return {os.path.relpath(p,REPOSITORY):digest(p) for p in sorted(files)}
