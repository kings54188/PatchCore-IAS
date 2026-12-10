"""Atomic, integrity-checked storage of an official PatchCore detection bank."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def _validate(bank):
    bank = np.asarray(bank)
    if bank.ndim != 2 or not bank.size or bank.dtype != np.float32 or not np.isfinite(bank).all():
        raise ValueError('bank must be nonempty finite 2D float32')
    return np.ascontiguousarray(bank)


def fit_official_bank(model, training_data, patch_grids=None):
    """Call upstream fit unchanged while counting the produced candidate embeddings."""
    original = model._embed
    candidate_count = [0]

    def counted(*args, **kwargs):
        if patch_grids is None:
            result = original(*args, **kwargs)
        else:
            if kwargs.get('provide_patch_shapes'):
                raise ValueError('unexpected nested patch-shape request')
            result, shapes = original(*args, provide_patch_shapes=True, **kwargs)
            patch_grids.append([int(x) for x in shapes[0]])
        candidate_count[0] += len(result)
        return result

    model._embed = counted
    try:
        model.fit(training_data)
    finally:
        model._embed = original
    return _validate(model.anomaly_scorer.detection_features), candidate_count[0]


def save_bank(path, bank, identity, statistics):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError('bank already exists')
    bank = _validate(bank)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix='.bank-pending-', dir=path.parent))
    data = temp / 'bank.npy'
    with data.open('xb') as f:
        np.save(f, bank, allow_pickle=False); f.flush(); os.fsync(f.fileno())
    meta = {'schema': 'm0-bank-v1', 'identity': identity, 'statistics': statistics,
            'bank_file_sha256': sha256_file(data), 'bank_raw_sha256': hashlib.sha256(bank.tobytes()).hexdigest(),
            'shape': list(bank.shape), 'dtype': str(bank.dtype)}
    with (temp / 'bank.json').open('x') as f:
        json.dump(meta, f, indent=2, sort_keys=True, allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())
    os.rename(temp, path)
    return meta


def load_bank(path, identity):
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        raise ValueError('bank directory missing or symlink')
    if {p.name for p in path.iterdir()} != {'bank.json', 'bank.npy'}:
        raise ValueError('bank file set mismatch')
    if any(p.is_symlink() or not p.is_file() for p in path.iterdir()):
        raise ValueError('invalid bank file')
    meta = json.loads((path / 'bank.json').read_text())
    if meta.get('schema') != 'm0-bank-v1' or meta.get('identity') != identity:
        raise ValueError('bank identity mismatch')
    data = path / 'bank.npy'
    if sha256_file(data) != meta.get('bank_file_sha256'):
        raise ValueError('bank file corrupted')
    bank = _validate(np.load(data, allow_pickle=False))
    if list(bank.shape) != meta.get('shape') or str(bank.dtype) != meta.get('dtype') or hashlib.sha256(bank.tobytes()).hexdigest() != meta.get('bank_raw_sha256'):
        raise ValueError('bank metadata mismatch')
    return bank, meta
