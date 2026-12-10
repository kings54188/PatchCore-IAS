"""D1 derived-view domain: derivation, definitions, and validation.

D1 is an *input-level* domain: the model input itself is the 224x224 center crop
(Resize shorter side to 256, bilinear, then 224 center crop) of the original
image, pixel-identical to the official PatchCore transform on PIL inputs.
Ground truth uses nearest-neighbor interpolation, exactly like the crop224
evaluation protocol. D2 is the original full-frame domain.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import PIL

D1_SCHEMA = 'd1-view-v1'
RESIZE_SHORT_EDGE = 256
CROP_SIZE = 224
D1_IMAGE_SIZE = (224, 224)
PROTOCOL_VERSION = 'crop224-empty-gt-v4'

D1_TRANSFORM = {
    'resize_short_edge': RESIZE_SHORT_EDGE,
    'resize_interpolation': 'bilinear on PIL image (antialias inherent); matches torchvision Resize(256) on PIL input',
    'crop_size': CROP_SIZE,
    'crop_rule': 'center crop; left = top = int(round((resized - crop) / 2.0))',
    'mask_interpolation': 'nearest neighbor, same as the crop224 evaluation protocol',
    'pixel_identity': 'derived image is pixel-identical to official PatchCore Resize(256)+CenterCrop(224) on the original PIL image',
}


def resize_crop_box(width, height, resize=RESIZE_SHORT_EDGE, crop=CROP_SIZE):
    """Resize/crop geometry with the same rounding as patchcore_export.geometry."""
    if min(width, height) <= 0 or resize < crop:
        raise ValueError('invalid image dimensions')
    if width <= height:
        rw, rh = resize, int(resize * height / width)
    else:
        rh, rw = resize, int(resize * width / height)
    left, top = int(round((rw - crop) / 2.0)), int(round((rh - crop) / 2.0))
    return rw, rh, left, top


def d1_image(image, resize=RESIZE_SHORT_EDGE, crop=CROP_SIZE):
    """Return the D1 crop as an RGB PIL image.

    Uses exactly the PIL code path that torchvision Resize+CenterCrop takes for
    PIL inputs, so the result is pixel-identical to the official transform.
    """
    image = image.convert('RGB')
    rw, rh, left, top = resize_crop_box(*image.size, resize=resize, crop=crop)
    return image.resize((rw, rh), Image.Resampling.BILINEAR).crop((left, top, left + crop, top + crop))


def d1_mask(mask, resize=RESIZE_SHORT_EDGE, crop=CROP_SIZE):
    """Return the D1 ground truth as a boolean (224, 224) array (nearest)."""
    gt = np.asarray(mask.convert('L')) > 0
    rw, rh, left, top = resize_crop_box(gt.shape[1], gt.shape[0], resize=resize, crop=crop)
    resized = Image.fromarray(gt.astype(np.uint8)).resize((rw, rh), Image.Resampling.NEAREST)
    return np.asarray(resized.crop((left, top, left + crop, top + crop))) > 0


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def derive_d1_category(rows, source, out, manifest_sha256, code_commit, code_dirty):
    """Derive one category's D1 view from verified manifest rows; never overwrite.

    ``rows`` are frozen-manifest dict rows for a single category, ``source`` the
    original (read-only) category view, ``out`` the derived category directory.
    Every source file is re-digested before use. An anomalous image whose
    original mask is empty violates the empty-GT protocol and aborts the run.
    Returns the sidecar dict (also written to ``out/d1_view.json``).
    """
    source, out = Path(source), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f'refusing existing D1 output: {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=f'.{out.name}-d1-pending-', dir=out.parent))
    records, empty_crop = {}, []
    try:
        for row in rows:
            src = source / row['image']
            if src.is_symlink() or not src.is_file():
                raise ValueError(f'missing source image: {src}')
            if _sha256_file(src) != row['image_sha256']:
                raise ValueError(f'source image digest mismatch: {row["image"]}')
            with Image.open(src) as im:
                original_wh = list(im.size)
                rw, rh, left, top = resize_crop_box(*im.size)
                crop = d1_image(im)
            if crop.size != D1_IMAGE_SIZE:
                raise ValueError(f'derived image is not 224x224: {row["image"]}')
            dst = temp / row['image']
            dst.parent.mkdir(parents=True, exist_ok=True)
            crop.save(dst, format='PNG')
            records[row['image']] = {'kind': 'image', 'source_sha256': row['image_sha256'],
                                     'derived_sha256': _sha256_file(dst), 'size': list(D1_IMAGE_SIZE),
                                     'original_wh': original_wh, 'resized_wh': [rw, rh],
                                     'crop_xywh': [left, top, CROP_SIZE, CROP_SIZE]}
            if row['mask']:
                m_src = source / row['mask']
                if m_src.is_symlink() or not m_src.is_file():
                    raise ValueError(f'missing source mask: {m_src}')
                if _sha256_file(m_src) != row['mask_sha256']:
                    raise ValueError(f'source mask digest mismatch: {row["mask"]}')
                with Image.open(m_src) as m:
                    if list(m.size) != original_wh:
                        raise ValueError('mask and image dimensions differ')
                    gt = d1_mask(m)
                    if not np.asarray(m.convert('L')).any():
                        raise ValueError(f'original mask is empty; protocol requires non-empty: {row["mask"]}')
                if not gt.any():
                    empty_crop.append(row['image'])
                m_dst = temp / row['mask']
                m_dst.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(gt.astype(np.uint8) * 255).save(m_dst, format='PNG')
                records[row['mask']] = {'kind': 'mask', 'source_sha256': row['mask_sha256'],
                                        'derived_sha256': _sha256_file(m_dst), 'size': list(D1_IMAGE_SIZE),
                                        'original_wh': original_wh, 'resized_wh': [rw, rh],
                                        'crop_xywh': [left, top, CROP_SIZE, CROP_SIZE]}
        sidecar = {
            'schema': D1_SCHEMA, 'category': rows[0]['category'] if rows else None,
            'manifest_sha256': manifest_sha256, 'source_root': str(source.resolve()),
            'code_commit': code_commit, 'code_dirty': code_dirty,
            'derivation_module_sha256': _sha256_file(__file__), 'pillow_version': PIL.__version__,
            'transform': dict(D1_TRANSFORM), 'protocol_version': PROTOCOL_VERSION,
            'empty_crop_policy': 'anomalous image with empty D1 mask keeps its image label; per-image pixel metrics null; global pixels include the 224x224 background; no PRO region',
            'empty_crop_anomalies': empty_crop,
            'val_images': [r['image'] for r in rows if r['split'] == 'val'],
            'counts': {'images': sum(1 for r in records.values() if r['kind'] == 'image'),
                       'masks': sum(1 for r in records.values() if r['kind'] == 'mask'),
                       'train': sum(1 for r in rows if r['split'] == 'train'),
                       'val': sum(1 for r in rows if r['split'] == 'val')},
            'files': records,
        }
        with (temp / 'd1_view.json').open('x') as f:
            json.dump(sidecar, f, indent=2, sort_keys=True, allow_nan=False)
            f.write('\n')
        os.rename(temp, out)
    except BaseException:
        # temp dir is deliberately left behind as evidence; never overwrite outputs
        raise
    return sidecar


def validate_d1_view(category_dir):
    """Verify a derived D1 category view against its sidecar; return the sidecar.

    Checks: real directory (no symlink), exact file set matches the sidecar,
    every file is a real 224x224 PNG whose digest equals the recorded derived
    SHA256, and every recorded source SHA256 is present.
    """
    category_dir = Path(category_dir)
    if category_dir.is_symlink() or not category_dir.is_dir():
        raise ValueError(f'invalid D1 view directory: {category_dir}')
    sidecar_path = category_dir / 'd1_view.json'
    if sidecar_path.is_symlink() or not sidecar_path.is_file():
        raise ValueError('missing D1 view sidecar d1_view.json')
    sidecar = json.loads(sidecar_path.read_text())
    if sidecar.get('schema') != D1_SCHEMA:
        raise ValueError('unsupported D1 view sidecar schema')
    records = sidecar.get('files')
    if not isinstance(records, dict) or not records:
        raise ValueError('empty D1 view file records')
    expected = {'d1_view.json', *records}
    for name in expected:
        p = category_dir / name
        if p.is_symlink() or not p.is_file():
            raise ValueError(f'missing or symlinked D1 view member: {name}')
    actual = set()
    stack = [category_dir]
    while stack:
        directory = stack.pop()
        with os.scandir(directory) as entries:
            for entry in entries:
                p = Path(entry.path)
                rel = p.relative_to(category_dir).as_posix()
                if entry.is_symlink():
                    raise ValueError(f'symlink forbidden in D1 view: {rel}')
                if entry.is_dir(follow_symlinks=False):
                    stack.append(p)
                elif entry.is_file(follow_symlinks=False):
                    actual.add(rel)
                else:
                    raise ValueError(f'special file forbidden in D1 view: {rel}')
    if actual != expected:
        raise ValueError(f'D1 view file set mismatch: extra={sorted(actual - expected)} missing={sorted(expected - actual)}')
    for name, record in records.items():
        p = category_dir / name
        with Image.open(p) as im:
            if im.format != 'PNG' or im.size != tuple(record.get('size', [])) or im.size != D1_IMAGE_SIZE:
                raise ValueError(f'D1 file is not a 224x224 PNG: {name}')
        if _sha256_file(p) != record.get('derived_sha256'):
            raise ValueError(f'D1 derived digest mismatch: {name}')
        if len(str(record.get('source_sha256', ''))) != 64:
            raise ValueError(f'missing source digest for {name}')
    return sidecar


def validate_d1_map(array):
    """A D1 anomaly map must be a finite 224x224 array on the D1 input frame."""
    arr = np.asarray(array)
    if arr.ndim != 2 or arr.shape != D1_IMAGE_SIZE or not np.isfinite(arr.astype(np.float64)).all():
        raise ValueError('D1 anomaly maps must be finite 224x224 arrays on the D1 input frame; no implicit resize, no post-hoc crop')
    return arr


def validate_d2_map(array, width, height):
    """A D2 anomaly map must be a finite array on the original full frame."""
    arr = np.asarray(array)
    if arr.ndim != 2 or arr.shape != (int(height), int(width)) or not np.isfinite(arr.astype(np.float64)).all():
        raise ValueError(f'D2 anomaly maps must be finite arrays of the original size {(int(width), int(height))}')
    return arr
