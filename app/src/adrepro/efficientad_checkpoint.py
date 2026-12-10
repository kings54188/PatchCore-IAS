"""Immutable, hash-checked EfficientAD training snapshots.

A partial directory or unexpected file is never resumed automatically. The
caller owns dataset/penalty validation and must pass the frozen identity.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
import random
from pathlib import Path
import numpy as np
import torch


def _canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def save_checkpoint(directory, identity, step, model, optimizer, scheduler, sampler, *, extra=None):
    path = Path(directory)
    if path.exists() or path.is_symlink(): raise FileExistsError('checkpoint already exists')
    if not isinstance(identity, dict) or not identity or not isinstance(step, int) or step < 0:
        raise ValueError('invalid checkpoint identity or step')
    # Ensure identity is strictly serializable before making any output.
    identity_bytes = _canonical(identity)
    # Persist plain JSON values, not string subclasses such as TorchVersion;
    # weights_only loading deliberately rejects arbitrary Python globals.
    identity = json.loads(identity_bytes)
    if extra is not None:
        extra = json.loads(_canonical(extra))
    path.mkdir(parents=True, exist_ok=False)
    ns = np.random.get_state()
    data = {'schema': 'efficientad-checkpoint-v1', 'identity': identity, 'step': step,
            'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'sampler_rng': sampler.getstate(), 'python_rng': random.getstate(), 'torch_rng': torch.get_rng_state(),
            'numpy_rng': [ns[0], ns[1].tolist(), int(ns[2]), int(ns[3]), float(ns[4])], 'extra': extra}
    if next(model.parameters()).device.type == 'cuda':
        data['cuda_rng'] = torch.cuda.get_rng_state_all()
    payload = path / 'checkpoint.pt'
    with payload.open('xb') as f:
        torch.save(data, f); f.flush(); os.fsync(f.fileno())
    meta = {'schema': 'efficientad-checkpoint-v1', 'step': step,
            'identity_sha256': hashlib.sha256(identity_bytes).hexdigest(),
            'checkpoint_sha256': hashlib.sha256(payload.read_bytes()).hexdigest()}
    with (path / 'metadata.json').open('xb') as f:
        f.write(_canonical(meta)); f.flush(); os.fsync(f.fileno())
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    return meta


def restore_checkpoint(directory, identity, model, optimizer, scheduler, sampler, *, return_extra=False):
    path = Path(directory)
    if path.is_symlink() or not path.is_dir(): raise ValueError('checkpoint missing or symlinked')
    if {p.name for p in path.iterdir()} != {'checkpoint.pt', 'metadata.json'}:
        raise ValueError('checkpoint contains missing or unregistered files')
    payload, meta_path = path / 'checkpoint.pt', path / 'metadata.json'
    if payload.is_symlink() or meta_path.is_symlink() or not payload.is_file() or not meta_path.is_file():
        raise ValueError('invalid checkpoint file')
    meta = json.loads(meta_path.read_bytes()); data = payload.read_bytes()
    if (meta.get('schema') != 'efficientad-checkpoint-v1'
        or meta.get('identity_sha256') != hashlib.sha256(_canonical(identity)).hexdigest()
        or meta.get('checkpoint_sha256') != hashlib.sha256(data).hexdigest()):
        raise ValueError('checkpoint identity or SHA256 mismatch')
    saved = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    if saved.get('schema') != 'efficientad-checkpoint-v1' or saved.get('identity') != identity or saved.get('step') != meta.get('step'):
        raise ValueError('checkpoint payload identity mismatch')
    is_cuda = next(model.parameters()).device.type == 'cuda'
    if is_cuda != ('cuda_rng' in saved):
        raise ValueError('checkpoint device RNG state mismatch; explicit migration required')
    model.load_state_dict(saved['model'], strict=True)
    optimizer.load_state_dict(saved['optimizer']); scheduler.load_state_dict(saved['scheduler'])
    sampler.setstate(saved['sampler_rng']); random.setstate(saved['python_rng']); torch.set_rng_state(saved['torch_rng'])
    n = saved['numpy_rng']; np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    if is_cuda:
        torch.cuda.set_rng_state_all(saved['cuda_rng'])
    return (saved['step'], saved.get('extra')) if return_extra else saved['step']
