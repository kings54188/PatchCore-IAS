#!/usr/bin/env python3
"""Prepare exactly two frozen normal images without extracting archive siblings."""
import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path, PurePosixPath
from PIL import Image
from first_gpu_data import MANIFEST_SHA256 as FROZEN_MANIFEST_SHA256, digest

MANIFEST = Path(__file__).resolve().parents[1] / 'configs/stage_a_manifest.csv'
MANIFEST_SHA256 = 'b76874909d85d4197ef2935e584fb1967438bfadc19ceefe1f125d4b40615ea2'

ARCHIVE = Path('/home/k/下载/metal_nut.tar.xz')
ARCHIVE_SHA256 = '86e3c8e163ceb19146ad3ddc408e85cc34ae02e0da430e07a73bac6bbb48532a'


def select(manifest):
    with Path(manifest).open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['category']=='metal_nut']
    refs = sorted((r for r in rows if r['split']=='train' and r['label']=='0' and r['defect_type']=='good'), key=lambda r:r['image'])
    normals = sorted((r for r in rows if r['split']=='val' and r['label']=='0' and r['defect_type']=='good'), key=lambda r:r['image'])
    if not refs or not normals: raise ValueError('missing frozen normal reference or validation image')
    selected = [refs[0], normals[0]]
    if len({r['image'] for r in selected}) != 2 or len({r['image_sha256'] for r in selected}) != 2:
        raise ValueError('reference and input must be distinct by ID and content')
    for r in selected:
        path = PurePosixPath(r['image'])
        expected = ('train','good') if r['split']=='train' else ('test','good')
        if path.is_absolute() or '..' in path.parts or len(path.parts)!=3 or path.parts[:2]!=expected or path.suffix!='.png' or r['mask']:
            raise ValueError('invalid selected manifest row')
        if len(r['image_sha256'])!=64 or any(c not in '0123456789abcdef' for c in r['image_sha256']):
            raise ValueError('invalid manifest digest')
    return selected


def scan_and_read(archive, rows):
    wanted = {'metal_nut/' + r['image']: r for r in rows}
    seen, types, found = set(), {'file':0, 'directory':0}, {}
    with tarfile.open(archive, 'r|xz') as tar:
        for member in tar:
            raw = member.name; path = PurePosixPath(raw)
            if path.is_absolute() or '..' in path.parts or '\\' in raw or not path.parts or path.parts[0] != 'metal_nut':
                raise ValueError('unsafe archive path')
            if not (member.isfile() or member.isdir()): raise ValueError('archive contains link or special file')
            canonical = str(path)
            if canonical in seen: raise ValueError('duplicate archive member')
            seen.add(canonical); types['file' if member.isfile() else 'directory'] += 1
            if canonical in wanted:
                if not member.isfile() or member.size > 20_000_000: raise ValueError('invalid selected member')
                # Only these two exact members are opened as files.
                data = tar.extractfile(member).read(member.size + 1)
                if len(data) != member.size or hashlib.sha256(data).hexdigest() != wanted[canonical]['image_sha256']:
                    raise ValueError('selected image hash or length mismatch')
                with Image.open(io.BytesIO(data)) as image:
                    if image.size != (int(wanted[canonical]['width']), int(wanted[canonical]['height'])):
                        raise ValueError('selected image dimensions mismatch')
                    image.verify()
                found[canonical] = data
    if set(found) != set(wanted): raise ValueError('selected member missing')
    return types, found


def verify(view, manifest=MANIFEST):
    rows = select(manifest); root = Path(view)
    if root.is_symlink() or not root.is_dir(): raise ValueError('invalid Stage A view')
    expected = {'metal_nut/'+r['image'] for r in rows}
    files = set()
    directories = {'metal_nut', 'metal_nut/train', 'metal_nut/train/good', 'metal_nut/test', 'metal_nut/test/good'}
    for p in root.rglob('*'):
        if p.is_symlink(): raise ValueError('symlinks forbidden in Stage A view')
        if p.is_file(): files.add(p.relative_to(root).as_posix())
        elif not p.is_dir() or p.relative_to(root).as_posix() not in directories: raise ValueError('unexpected filesystem member')
    if files != expected: raise ValueError('Stage A view file set mismatch')
    for r in rows:
        if digest(root/'metal_nut'/r['image']) != r['image_sha256']: raise ValueError('Stage A file hash mismatch')
    return [{'id':r['image'],'image':r['image'],'image_sha256':r['image_sha256'], 'split':r['split'], 'label':0} for r in rows]


def prepare(archive, manifest, out, archive_sha, manifest_sha):
    if digest(Path(archive)) != archive_sha or digest(Path(manifest)) != manifest_sha:
        raise ValueError('archive or manifest digest mismatch')
    out = Path(out)
    if out.exists() or out.is_symlink(): raise ValueError('output already exists')
    rows = select(manifest); counts, found = scan_and_read(archive, rows)
    # Writes start only after the complete archive scan and both digest checks.
    for name, data in found.items():
        p = out/name; p.parent.mkdir(parents=True, exist_ok=True)
        with p.open('xb') as f: f.write(data)
    return counts, verify(out, manifest)


def main():
    p=argparse.ArgumentParser(); p.add_argument('action', choices=['prepare','verify']); p.add_argument('--view',required=True)
    args=p.parse_args()
    if digest(MANIFEST)!=MANIFEST_SHA256: raise SystemExit('frozen manifest hash mismatch')
    if args.action=='prepare':
        counts, rows=prepare(ARCHIVE, MANIFEST, args.view, ARCHIVE_SHA256, MANIFEST_SHA256)
        print(json.dumps({'archive_types':counts,'images':rows},indent=2))
    else:
        print(json.dumps({'images':verify(args.view)},indent=2))

if __name__=='__main__': main()
