"""Canonical few-shot reference lists shared by downstream model adapters."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .data import few_shot_refs

CATEGORIES = ('metal_nut', 'screw', 'cable', 'transistor', 'grid')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def make_references(items, rows, view, category, shot, seed, manifest_sha256):
    if category not in CATEGORIES or shot not in (1, 4) or seed not in (0, 1, 2):
        raise ValueError('invalid few-shot matrix member')
    root = (Path(view) / category).resolve()
    by_image = {r['image']: r for r in rows if r['category'] == category and r['split'] == 'train'}
    selected = few_shot_refs(items, category, shot, seed)
    records = []
    for index, item in enumerate(selected):
        row = by_image.get(item.image)
        path = root / item.image
        if row is None or path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f'missing or invalid reference {item.image}')
        actual = digest(path)
        if actual != row['image_sha256']:
            raise ValueError(f'reference digest mismatch {item.image}')
        records.append({'order': index, 'path': f'{category}/{item.image}', 'sha256': actual})
    return {'schema': 'shared-fewshot-references-v1', 'category': category, 'shot': shot,
            'reference_seed': seed, 'selection': 'few_shot_refs sorted slice',
            'manifest_sha256': manifest_sha256, 'references': records}


def bank_identity(reference_file, model_config, coreset_seed=0):
    path = Path(reference_file)
    ref = json.loads(path.read_bytes())
    if (ref.get('schema') != 'shared-fewshot-references-v1' or ref.get('shot') not in (1, 4)
        or ref.get('reference_seed') not in (0, 1, 2) or coreset_seed != 0
        or not isinstance(model_config, dict) or not model_config
        or len(ref.get('references', [])) != ref['shot']):
        raise ValueError('invalid reference manifest or model config')
    return {'category': ref['category'], 'shot': ref['shot'], 'reference_seed': ref['reference_seed'],
            'coreset_seed': coreset_seed, 'reference_manifest_sha256': digest(path),
            'model_config': model_config}
