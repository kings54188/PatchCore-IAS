"""Single-process, resumable batch export over a caller-verified data view."""
import hashlib
import json
import os
import tempfile
import time
import fcntl
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from .patchcore_export import predict_stages, write_export


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''): h.update(part)
    return h.hexdigest()


def _save_index(path, value):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n'); f.flush(); os.fsync(f.fileno()); name = f.name
    os.replace(name, path)


def _export_verified(model, view, out, rows, provenance, predictor, category, fail_fast):
    """Export only val rows from a previously hash-verified view. One writer at a time."""
    if category not in ('metal_nut', 'screw', 'cable', 'transistor', 'grid'):
        raise ValueError('unsupported category')
    view, out = Path(view), Path(out)
    val = [r for r in rows if r['split'] == 'val']
    if len({r['image'] for r in rows}) != len(rows) or not val:
        raise ValueError('duplicate or empty manifest')
    for r in val:
        p = PurePosixPath(r['image'])
        if p.is_absolute() or '..' in p.parts or len(p.parts) != 3 or p.parts[0] != 'test':
            raise ValueError('invalid validation image ID')
    bank = np.ascontiguousarray(model.anomaly_scorer.detection_features)
    if bank.ndim != 2 or bank.shape[0] != provenance.get('memory_bank_size') or not np.isfinite(bank).all():
        raise ValueError('invalid memory bank')
    bank_sha = hashlib.sha256(bank.tobytes()).hexdigest()
    config = dict(provenance, category=category, memory_bank_sha256=bank_sha, memory_bank_shape=list(bank.shape), memory_bank_dtype=str(bank.dtype))
    signature = hashlib.sha256(json.dumps({'rows': rows, 'provenance': config}, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if out.is_symlink(): raise ValueError('output root cannot be a symlink')
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / 'index.json'
    if index_path.is_symlink(): raise ValueError('index cannot be a symlink')
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index.get('signature') != signature: raise ValueError('resume fingerprint mismatch')
    else:
        if any(p.name != '.lock' for p in out.iterdir()): raise ValueError('output directory is not empty')
        index = {'schema': 'patchcore-batch-v1', 'signature': signature, 'samples': {r['image']: {'status': 'pending'} for r in val}}
        _save_index(index_path, index)
    if set(index['samples']) != {r['image'] for r in val}: raise ValueError('index IDs mismatch')
    if any(p.name not in ('.lock', 'index.json', 'samples') for p in out.iterdir()):
        raise ValueError('unregistered or temporary export artifact')
    sample_root = out / 'samples'
    if sample_root.is_symlink(): raise ValueError('sample directory cannot be a symlink')
    sample_root.mkdir(exist_ok=True)
    # Validate every registered output and reject all orphan or temporary entries
    # before predicting any pending sample.
    allowed = set()
    required = {'metadata.json', 'prediction.json', 'neighbor_distances.npy', 'neighbor_indices.npy', 'patch_scores.npy', 'upsampled.npy', 'smoothed.npy'}
    for row in val:
        image_id = row['image']; record = index['samples'][image_id]
        target = sample_root / hashlib.sha256(image_id.encode()).hexdigest()
        if record.get('status') not in ('pending', 'running', 'failed', 'complete'):
            raise ValueError('invalid sample state')
        if record['status'] == 'complete':
            if record.get('path') != str(target.relative_to(out)) or set(record.get('files', {})) != required:
                raise ValueError('completed export file list invalid')
            if target.is_symlink() or not target.is_dir():
                raise ValueError(f'completed export corrupted: {image_id}')
            if {p.name for p in target.iterdir()} != required:
                raise ValueError(f'completed export corrupted: {image_id}')
            for name, sha in record['files'].items():
                path = target / name
                if path.is_symlink() or not path.is_file() or digest(path) != sha:
                    raise ValueError(f'completed export corrupted: {image_id}')
            allowed.add(target.name)
        elif target.exists() or target.is_symlink():
            raise ValueError(f'unregistered sample conflict: {image_id}')
    if {p.name for p in sample_root.iterdir()} != allowed:
        raise ValueError('unregistered or temporary sample conflict')
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
          transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])
    for row in val:
        image_id = row['image']; record = index['samples'][image_id]
        target = sample_root / hashlib.sha256(image_id.encode()).hexdigest()
        if record['status'] == 'complete':
            continue
        record.update(status='running'); record.pop('error', None); _save_index(index_path, index)
        try:
            image_path = view / category / image_id
            if image_path.is_symlink() and tuple(image_path.resolve().parts[-4:]) != (category, *Path(image_id).parts):
                raise ValueError('image symlink target mismatch')
            if digest(image_path) != row['image_sha256']: raise ValueError('input SHA256 mismatch')
            with Image.open(image_path) as im:
                image = im.convert('RGB'); original_wh = image.size; tensor = tf(image).unsqueeze(0)
            started = time.perf_counter()
            stages = predictor(model, tensor)
            inference_seconds = time.perf_counter() - started
            item_provenance = dict(config, image_sha256=row['image_sha256'], mask_id=row.get('mask', ''), mask_sha256=row.get('mask_sha256', ''), inference_seconds=inference_seconds)
            with tempfile.TemporaryDirectory(prefix='.pending-', dir=sample_root) as temp:
                staged = Path(temp) / 'sample'
                write_export(staged, image_id, original_wh, stages, item_provenance, rows)
                files = {p.name: digest(p) for p in sorted(staged.iterdir()) if p.is_file()}
                os.rename(staged, target)
            record.clear(); record.update(status='complete', path=str(target.relative_to(out)), files=files)
        except Exception as exc:
            record.clear(); record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
            _save_index(index_path, index)
            if fail_fast or isinstance(exc, torch.cuda.OutOfMemoryError):
                raise
            continue
        _save_index(index_path, index)
    return index


def export_verified(model, view, out, rows, provenance, predictor=predict_stages, category='metal_nut', fail_fast=False):
    """Serialize writers; OS releases the advisory lock on process termination."""
    out = Path(out)
    if out.is_symlink(): raise ValueError('output root cannot be a symlink')
    out.mkdir(parents=True, exist_ok=True)
    lock = out / '.lock'
    if lock.is_symlink(): raise ValueError('lock cannot be a symlink')
    with lock.open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _export_verified(model, view, out, rows, provenance, predictor, category, fail_fast)
