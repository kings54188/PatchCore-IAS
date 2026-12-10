"""ID-keyed evaluation on original image coordinates; no threshold fitting.

Maps must match the declared original or crop coordinate system. Ground-truth
masks alone are transformed using nearest-neighbor interpolation when cropping.
"""
import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from .metrics import aupro

PROTOCOL_VERSION = 'crop224-empty-gt-v4'


def evaluate(rows, view, prediction_file, category='metal_nut'):
    if category not in ('metal_nut', 'screw', 'cable', 'transistor', 'grid'):
        raise ValueError('unsupported category')
    view, prediction_file = Path(view), Path(prediction_file)
    raw = json.loads(prediction_file.read_text())
    if not isinstance(raw, list):
        raise ValueError('predictions must be a list')
    by_id = {}
    for record in raw:
        key = record['id']
        if key in by_id:
            raise ValueError(f'duplicate prediction: {key}')
        by_id[key] = record
    expected = {r['id'] for r in rows}
    if len(expected) != len(rows) or set(by_id) != expected:
        raise ValueError('missing, duplicate, or extra sample IDs')
    if len({r.get('geometry') for r in raw}) != 1:
        raise ValueError('mixed map geometry')
    map_geometry = raw[0]['geometry'] if raw else None
    labels, scores, maps, gts, per_image = [], [], [], [], []
    for row in rows:
        record = by_id[row['id']]
        if record.get('geometry') not in ('full_image', 'center_crop_224'):
            raise ValueError(f"unsupported map geometry: {row['id']}")
        score = float(record['score'])
        if not np.isfinite(score):
            raise ValueError('non-finite score')
        rel = PurePosixPath(record['map'])
        if rel.is_absolute() or '..' in rel.parts or rel.suffix != '.npy':
            raise ValueError('unsafe map path')
        map_path = prediction_file.parent / str(rel)
        if not map_path.resolve().is_relative_to(prediction_file.parent.resolve()):
            raise ValueError('map path escapes prediction directory')
        arr = np.load(map_path, allow_pickle=False)
        if arr.ndim != 2 or not arr.size or not np.isfinite(arr).all():
            raise ValueError('map must be finite and two-dimensional')
        image_path = view / category / row['image']
        with Image.open(image_path) as image:
            size = image.size
        if row['label']:
            with Image.open(view / category / row['mask']) as image:
                if image.size != size:
                    raise ValueError(f"mask and image dimensions differ: {row['id']}")
                gt = np.asarray(image.convert('L')) > 0
            if not gt.any():
                raise ValueError(f"anomalous mask is empty: {row['id']}")
        else:
            gt = np.zeros((size[1], size[0]), dtype=bool)
        if record['geometry'] == 'full_image':
            if arr.shape != (size[1], size[0]):
                raise ValueError('full-image map shape must equal original GT; no implicit resize')
        else:
            from .patchcore_export import geometry
            expected_geometry = geometry(*size)
            if record.get('transform') != expected_geometry or arr.shape != (224, 224):
                raise ValueError('crop transform or map shape mismatch')
            rw, rh = expected_geometry['resized_wh']
            left, top, width, height = expected_geometry['crop_xywh']
            gt_image = Image.fromarray(gt.astype(np.uint8)).resize((rw, rh), Image.Resampling.NEAREST)
            gt = np.asarray(gt_image.crop((left, top, left + width, top + height))).astype(bool)
        positive = int(gt.sum())
        both = bool(gt.any() and not gt.all())
        per_image.append({'id': row['id'], 'label': int(row['label']),
                          'gt_positive_pixels': positive,
                          'pixel_auroc': float(roc_auc_score(gt.ravel(), arr.ravel())) if both else None,
                          'pixel_ap': float(average_precision_score(gt.ravel(), arr.ravel())) if both else None,
                          'anomaly_outside_crop': bool(row['label'] and not gt.any())})
        labels.append(row['label']); scores.append(score); maps.append(arr.astype(np.float32)); gts.append(gt)
    if len(per_image) != len(rows):
        raise ValueError('per-image accounting mismatch')
    if set(labels) != {0, 1}:
        raise ValueError('both image classes are required')
    pixels = np.concatenate([x.ravel() for x in maps])
    truth = np.concatenate([x.ravel() for x in gts])
    if truth.all() or not truth.any():
        raise ValueError('both pixel classes are required')
    return {'image_auroc': float(roc_auc_score(labels, scores)),
            'image_ap': float(average_precision_score(labels, scores)),
            'pixel_auroc': float(roc_auc_score(truth, pixels)),
            'pixel_ap': float(average_precision_score(truth, pixels)),
            'aupro_30': float(aupro(maps, gts)), 'count': len(rows),
            'protocol_version': PROTOCOL_VERSION,
            'map_geometry': map_geometry,
            'pixel_positive_total': int(truth.sum()),
            'per_image': per_image,
            'empty_crop_anomalies': [r['id'] for r in per_image if r['anomaly_outside_crop']],
            'empty_crop_policy': 'image label unchanged; empty crop contributes background pixels and no PRO region',
            'image_label_semantics': 'original image label; pixel GT restricted to the observed map domain',
            'map_protocol': 'explicit full-image or resize-center-crop; GT nearest resize/crop; no map resize'}
