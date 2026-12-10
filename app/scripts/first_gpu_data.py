#!/usr/bin/env python3
"""Create or verify a closed, manifest-checked metal_nut 1-shot data view."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path('/home/k/projects/exeriment/exeriment0/rtx4090_migration/payload/runtime/train_val_only_manifest.csv')
MANIFEST_SHA256 = '9872f05c1080da92fa8247bbe42de4ccb7fc701d510a42fecce49d6f8bd2f954'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def records(manifest):
    with Path(manifest).open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['category'] == 'metal_nut']
    train = sorted((r for r in rows if r['split'] == 'train' and r['label'] == '0'), key=lambda r: r['image'])
    val = sorted((r for r in rows if r['split'] == 'val'), key=lambda r: r['image'])
    if not train or not val or {r['label'] for r in val} != {'0', '1'}:
        raise ValueError('missing reference or evaluation classes')
    result = []
    for r in [train[0], *val]:
        p = PurePosixPath(r['image'])
        label = int(r['label'])
        expected = ('train', 'good') if r['split'] == 'train' else ('test', r['defect_type'])
        if p.is_absolute() or '..' in p.parts or len(p.parts) != 3 or p.parts[:2] != expected or p.suffix != '.png':
            raise ValueError(f'invalid image path: {p}')
        if r['defect_type'] not in {'good', 'bent', 'color', 'flip', 'scratch'}:
            raise ValueError(f'invalid defect type: {p}')
        if (label == 0) != (r['defect_type'] == 'good') or label not in (0, 1):
            raise ValueError(f'invalid label: {p}')
        mask = r['mask']
        if label == 1:
            expected_mask = f"ground_truth/{r['defect_type']}/{p.stem}_mask.png"
            if mask != expected_mask:
                raise ValueError(f'mask mismatch: {p}')
        elif mask:
            raise ValueError(f'unexpected normal mask: {p}')
        for key in ['image_sha256'] + (['mask_sha256'] if mask else []):
            if len(r[key]) != 64 or any(c not in '0123456789abcdef' for c in r[key]):
                raise ValueError(f'invalid digest: {p}')
        result.append({'id': str(p), 'label': label, 'image': str(p), 'image_sha256': r['image_sha256'],
                       'mask': mask, 'mask_sha256': r['mask_sha256'], 'split': r['split']})
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('duplicate image')
    return result


def verify(view, manifest):
    view = Path(view)
    rows = records(manifest)
    expected = {}
    for r in rows:
        expected['metal_nut/' + r['image']] = r['image_sha256']
        if r['mask']:
            expected['metal_nut/' + r['mask']] = r['mask_sha256']
    # Do not follow directory symlinks: reject them and every unexpected file.
    actual = set()
    allowed_dirs = {'metal_nut', 'metal_nut/train', 'metal_nut/train/good', 'metal_nut/test', 'metal_nut/ground_truth'}
    allowed_dirs.update('metal_nut/test/' + x for x in ('good', 'bent', 'color', 'flip', 'scratch'))
    allowed_dirs.update('metal_nut/ground_truth/' + x for x in ('bent', 'color', 'flip', 'scratch'))
    missing_dirs = [d for d in allowed_dirs if not (view / d).is_dir()]
    if missing_dirs:
        raise ValueError(f'missing required directories: {sorted(missing_dirs)}')
    for p in view.rglob('*'):
        if p.is_symlink() and p.is_dir():
            raise ValueError(f'directory symlink forbidden: {p}')
        if p.is_dir() and p.relative_to(view).as_posix() not in allowed_dirs:
            raise ValueError(f'unexpected directory: {p}')
        if p.is_file() or p.is_symlink():
            actual.add(p.relative_to(view).as_posix())
    if actual != set(expected):
        raise ValueError(f'file set mismatch: missing={sorted(set(expected)-actual)[:5]}, extra={sorted(actual-set(expected))[:5]}')
    for rel, sha in expected.items():
        candidate = view / rel
        if candidate.is_symlink() and tuple(candidate.resolve().parts[-len(Path(rel).parts):]) != Path(rel).parts:
            raise ValueError(f'symlink target does not match manifest path: {rel}')
        if digest(candidate) != sha:
            raise ValueError(f'digest mismatch: {rel}')
    return rows


def create(source, view, manifest):
    source, view = Path(source).resolve(), Path(view).absolute()
    rows = records(manifest)
    if view.exists() or view.is_symlink():
        raise ValueError(f'output already exists: {view}')
    sources = []
    for r in rows:
        for key in ('image', 'mask'):
            if not r[key]:
                continue
            src = source / 'metal_nut' / r[key]
            if src.resolve() != src or not src.resolve().is_relative_to(source / 'metal_nut') or digest(src) != r[key + '_sha256']:
                raise ValueError(f'source path or digest mismatch: {src}')
            sources.append((src, view / 'metal_nut' / r[key]))
    for src, dst in sources:
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(src.resolve())
    for d in ('bent', 'color', 'flip', 'scratch', 'good'):
        (view / 'metal_nut' / 'test' / d).mkdir(parents=True, exist_ok=True)
        if d != 'good':
            (view / 'metal_nut' / 'ground_truth' / d).mkdir(parents=True, exist_ok=True)
    return verify(view, manifest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=['create', 'verify'])
    ap.add_argument('--source')
    ap.add_argument('--view', required=True)
    ap.add_argument('--manifest', default=str(MANIFEST))
    ap.add_argument('--records', required=True)
    args = ap.parse_args()
    if digest(Path(args.manifest)) != MANIFEST_SHA256:
        raise SystemExit('frozen manifest SHA256 mismatch')
    if args.action == 'create' and not args.source:
        ap.error('create requires --source')
    rows = create(args.source, args.view, args.manifest) if args.action == 'create' else verify(args.view, args.manifest)
    target = Path(args.records)
    target.mkdir(parents=True, exist_ok=True)
    for name, subset in [('reference_manifest.json', [r for r in rows if r['split'] == 'train']),
                         ('evaluation_manifest.json', [r for r in rows if r['split'] == 'val'])]:
        (target / name).write_text(json.dumps(subset, indent=2) + '\n')
    print(f'verified {len(rows)-1} evaluation images and one reference')

if __name__ == '__main__':
    main()
