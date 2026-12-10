"""Fail-closed on-disk run state and checkpoint registry for few-shot runs."""
from __future__ import annotations
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import tempfile


def _sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def _safe_name(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or str(p) != name or name in ('state.json', 'identity.json', '.lock'):
        raise ValueError('unsafe registered path')
    return p


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.state-pending-', delete=False) as f:
        f.write(data); f.flush(); os.fsync(f.fileno()); temp = f.name
    os.replace(temp, path)


class RunState:
    """A lock and registry: unexpected files always require human review."""
    def __init__(self, root, identity, resume=False, inspect=False):
        self.root = Path(root)
        self.inspect = inspect
        if inspect and not resume:
            raise ValueError('inspection requires existing run')
        if self.root.is_symlink():
            raise ValueError('symlinked run forbidden')
        if resume:
            if not self.root.is_dir():
                raise ValueError('missing run')
        else:
            self.root.mkdir(parents=True, exist_ok=False)
        lockpath = self.root / '.lock'
        if lockpath.is_symlink():
            raise ValueError('symlinked lock')
        self.lock = lockpath.open('a+b')
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume:
                if (self.root / 'identity.json').is_symlink() or (self.root / 'state.json').is_symlink():
                    raise ValueError('symlinked metadata')
                if json.loads((self.root / 'identity.json').read_bytes()) != identity:
                    raise ValueError('run identity mismatch')
                self.state = json.loads((self.root / 'state.json').read_bytes())
                self.verify()
                if self.state['status'] == 'complete' and not inspect:
                    raise ValueError('completed run cannot resume')
                if self.state['status'] not in ('pending', 'running', 'failed', 'complete'):
                    raise ValueError('invalid state')
            else:
                with (self.root / 'identity.json').open('xb') as f: f.write(_bytes(identity))
                self.state = {'schema': 'fewshot-run-state-v1', 'status': 'pending', 'files': {}}
                with (self.root / 'state.json').open('xb') as f: f.write(_bytes(self.state))
        except BaseException:
            self.lock.close()
            raise

    def verify(self):
        if self.state.get('schema') != 'fewshot-run-state-v1' or not isinstance(self.state.get('files'), dict):
            raise ValueError('invalid state')
        expected = {'state.json', 'identity.json', '.lock'} | set(self.state['files'])
        allowed_dirs = {str(parent) for name in self.state['files'] for parent in _safe_name(name).parents if str(parent) != '.'}
        actual = set()
        for p in self.root.rglob('*'):
            if p.is_symlink(): raise ValueError('symlink in run')
            if p.is_file(): actual.add(p.relative_to(self.root).as_posix())
            elif p.is_dir():
                if p.relative_to(self.root).as_posix() not in allowed_dirs:
                    raise ValueError('unregistered run directory')
            else: raise ValueError('special file in run')
        if expected != actual:
            raise ValueError('unregistered or missing run files')
        for name, digest in self.state['files'].items():
            _safe_name(name)
            if _sha(self.root / name) != digest:
                raise ValueError(f'registered file digest mismatch: {name}')

    def start(self):
        if self.inspect: raise ValueError('inspection is read only')
        self.verify()
        if self.state['status'] not in ('pending', 'running', 'failed'):
            raise ValueError('completed run cannot start')
        self.state['status'] = 'running'; _atomic(self.root / 'state.json', _bytes(self.state))

    def register(self, name):
        self.register_many([name])

    def register_many(self, names):
        if self.inspect: raise ValueError('inspection is read only')
        if self.state['status'] != 'running': raise ValueError('run not running')
        if not names or len(set(names)) != len(names): raise ValueError('invalid output names')
        pending = {}
        for name in names:
            _safe_name(name)
            if name in self.state['files']: raise ValueError('file already registered')
            target = self.root / name
            if target.is_symlink() or not target.is_file() or not target.resolve().is_relative_to(self.root.resolve()):
                raise ValueError('invalid output file')
            pending[name] = _sha(target)
        self.state['files'].update(pending)
        try:
            self.verify()
            _atomic(self.root / 'state.json', _bytes(self.state))
        except BaseException:
            for name in pending: del self.state['files'][name]
            raise

    def finish(self, status):
        if self.inspect: raise ValueError('inspection is read only')
        if status not in ('failed', 'complete') or self.state['status'] != 'running':
            raise ValueError('invalid state transition')
        self.verify()
        required = {'references.json', 'bank/bank.npy', 'bank/bank.json', 'inference/predictions.json', 'inference/run.json', 'metrics.json'}
        if status == 'complete' and not required <= set(self.state['files']):
            raise ValueError('missing required completed outputs')
        self.state['status'] = status; _atomic(self.root / 'state.json', _bytes(self.state))

    def close(self):
        self.lock.close()
