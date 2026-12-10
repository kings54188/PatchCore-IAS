"""Verify the frozen shared reference matrix before any few-shot run."""
import hashlib
import json
from pathlib import Path, PurePosixPath
from .domains import validate_d1_view
from .fewshot_manifest import CATEGORIES


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def plan(index_path, d1_root, source_root, expected_index_sha256, expected_manifest_sha256, config, weights_sha256, code_commit):
    index_path, root, source_root = Path(index_path), Path(d1_root), Path(source_root)
    if index_path.is_symlink() or digest(index_path) != expected_index_sha256:
        raise ValueError('reference index digest mismatch')
    if not isinstance(config, dict) or not config or len(weights_sha256) != 64 or len(code_commit) != 40:
        raise ValueError('invalid model identity')
    index = json.loads(index_path.read_bytes())
    if index.get('manifest_sha256') != expected_manifest_sha256:
        raise ValueError('frozen manifest identity mismatch')
    views = {c: validate_d1_view(root / c) for c in CATEGORIES}
    for c, view in views.items():
        if view.get('category') != c or view.get('manifest_sha256') != expected_manifest_sha256:
            raise ValueError('D1 category or manifest mismatch')
    identities = {}
    for entry in index['lists']:
        cat, shot, seed = entry['category'], entry['shot'], entry['seed']
        key = (cat, shot, seed)
        if cat not in CATEGORIES or shot not in (1, 4) or seed not in (0, 1, 2) or key in identities:
            raise ValueError('invalid or duplicate matrix entry')
        rel = PurePosixPath(entry['path'])
        if rel.is_absolute() or '..' in rel.parts or str(rel) != entry['path']:
            raise ValueError('unsafe reference manifest path')
        ref_path = index_path.parent / str(rel)
        if ref_path.is_symlink() or not ref_path.resolve().is_relative_to(index_path.parent.resolve()) or digest(ref_path) != entry['sha256']:
            raise ValueError('reference manifest digest mismatch')
        ref = json.loads(ref_path.read_bytes())
        if (ref.get('schema') != 'shared-fewshot-references-v1' or ref.get('category') != cat or ref.get('shot') != shot
            or ref.get('reference_seed') != seed or ref.get('manifest_sha256') != expected_manifest_sha256
            or len(ref.get('references', [])) != shot):
            raise ValueError('reference manifest identity mismatch')
        selected = []
        for i, item in enumerate(ref['references']):
            p = PurePosixPath(item['path'])
            if item.get('order') != i or len(p.parts) != 4 or p.parts[:3] != (cat, 'train', 'good') or '..' in p.parts:
                raise ValueError('invalid reference order or path')
            relative = '/'.join(p.parts[1:]); rec = views[cat]['files'].get(relative)
            if not rec or rec.get('source_sha256') != item['sha256'] or rec.get('kind') != 'image':
                raise ValueError('reference source digest mismatch')
            source = source_root / cat / relative
            if (source.is_symlink() or not source.is_file() or
                not source.resolve().is_relative_to((source_root / cat).resolve()) or digest(source) != item['sha256']):
                raise ValueError('reference source file digest mismatch')
            selected.append({'path': relative, 'source_sha256': item['sha256'], 'd1_sha256': rec['derived_sha256']})
        if len({r['path'] for r in selected}) != shot:
            raise ValueError('duplicate reference')
        identities[key] = {'category': cat, 'shot': shot, 'reference_seed': seed, 'coreset_seed': 0,
                           'domain': 'd1', 'experiment': 'fewshot', 'reference_manifest_sha256': entry['sha256'],
                           'references': selected, 'd1_sidecar_sha256': digest(root / cat / 'd1_view.json'),
                           'frozen_manifest_sha256': expected_manifest_sha256, 'model_config': config,
                           'weights_sha256': weights_sha256, 'code_commit': code_commit,
                           'protocol_version': 'crop224-empty-gt-v4'}
    expected = {(cat, shot, seed) for cat in CATEGORIES for shot in (1, 4) for seed in (0, 1, 2)}
    if set(identities) != expected:
        raise ValueError('incomplete 30-run reference matrix')
    return identities
