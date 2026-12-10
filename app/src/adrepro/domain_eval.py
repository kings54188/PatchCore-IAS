"""Domain-checked evaluation for D1 (input-level 224 crop) and D2 (full frame).

D1 evaluation consumes maps that are already on the 224x224 D1 input frame and
the derived D1 view; no second crop or implicit resize ever happens. A full-frame
map passed off as D1 is rejected: its shape (original HxW) cannot equal the D1
frame, and geometry 'full_image' or crop transforms with an original-domain
transform dictionary are refused. D2 evaluation is used only for the
AnomalyDINO supplementary full-frame comparison and never enters the three-model
D1 ranking.
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from .aggregate import macro_average
from .domains import PROTOCOL_VERSION, validate_d1_map, validate_d1_view, validate_d2_map
from .d1_inference import verify_d1_run, sha
from .metrics import aupro
from .unified_eval import evaluate as evaluate_original

METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_30')
DOMAINS = ('d1', 'd2')
# Models allowed in the three-model D1 ranking; D2 supplementary never mixes in.
RANKING_MODELS = ('m0_patchcore', 'm1_efficientad', 'm2_anomalydino')
D2_SUPPLEMENTARY_MODELS = ('m2_anomalydino',)


def _load_maps_file(prediction_file):
    """Load a predictions list and every referenced map, with path checks."""
    prediction_file = Path(prediction_file)
    raw = json.loads(prediction_file.read_text())
    if not isinstance(raw, list) or not raw:
        raise ValueError('predictions must be a nonempty list')
    by_id = {}
    for record in raw:
        if record['id'] in by_id:
            raise ValueError(f"duplicate prediction: {record['id']}")
        by_id[record['id']] = record
    for record in raw:
        rel = PurePosixPath(record['map'])
        if rel.is_absolute() or '..' in rel.parts or rel.suffix != '.npy':
            raise ValueError('unsafe map path')
        map_path = prediction_file.parent / str(rel)
        if not map_path.resolve().is_relative_to(prediction_file.parent.resolve()):
            raise ValueError('map path escapes prediction directory')
        arr = np.load(map_path, allow_pickle=False)
        if not np.isfinite(np.asarray(arr, dtype=np.float64)).all():
            raise ValueError('non-finite map values')
        record['_array'] = np.asarray(arr)
    return raw, by_id


def evaluate_d1(rows, d1_view, prediction_file, category='metal_nut'):
    """Evaluate a D1 run: maps on the 224x224 D1 frame, GT from the derived view.

    ``rows`` are frozen-manifest val rows for one category; ``d1_view`` is the
    derived D1 category directory (validated here). Per-image pixel metrics are
    null for empty-crop anomalies; their 224x224 all-background pixels join the
    global pixel pools, exactly like protocol crop224-empty-gt-v4.
    """
    if category not in ('metal_nut', 'screw', 'cable', 'transistor', 'grid'):
        raise ValueError('unsupported category')
    d1_view = Path(d1_view)
    # Accept either the derived root (root/<category>/d1_view.json) or the
    # category directory itself as the view argument.
    category_dir = d1_view / category
    if not (category_dir / 'd1_view.json').is_file():
        category_dir = d1_view
    sidecar = validate_d1_view(category_dir)
    if sidecar.get('category') != category:
        raise ValueError('D1 category mismatch')
    run = verify_d1_run(category_dir, prediction_file, sidecar)
    raw, by_id = _load_maps_file(prediction_file)
    if rows and isinstance(rows[0].get('split'), str):
        expected = [r for r in rows if r['split'] == 'val']
    else:
        expected = list(rows)
    if {r['id'] for r in expected} != set(by_id) or set(sidecar['val_images']) != set(by_id):
        raise ValueError('missing, duplicate, or extra sample IDs')
    runtime = []
    # A derived view shares the manifest ID space, so row['image'] == row['id'].
    for row in expected:
        record = by_id[row['id']]
        if record.get('domain', 'd1') != 'd1':
            raise ValueError(f"non-D1 prediction in D1 evaluation: {row['id']}")
        if record.get('geometry') not in (None, 'd1_input_frame'):
            raise ValueError(f"full-frame or crop-transform geometry cannot be D1: {row['id']}")
        arr = validate_d1_map(record['_array'])
        # Post-hoc crop detection: an original-domain transform dictionary, or a
        # transform whose original_wh differs from the 224x224 D1 frame, means the
        # model saw the full image and only the output was cropped.
        transform = record.get('transform')
        if transform is not None:
            if transform.get('original_wh') != [224, 224]:
                raise ValueError('post-hoc crop of a full-image map cannot masquerade as D1')
        score = float(record['score'])
        if not np.isfinite(score):
            raise ValueError('non-finite score')
        with Image.open(category_dir / row['image']) as im:
            if im.size != (224, 224):
                raise ValueError(f"D1 input image is not 224x224: {row['id']}")
        if row['label']:
            with Image.open(category_dir / row['mask']) as im:
                gt = np.asarray(im.convert('L')) > 0
                if im.size != (224, 224):
                    raise ValueError(f"D1 ground truth is not 224x224: {row['id']}")
        else:
            gt = np.zeros((224, 224), dtype=bool)
        runtime.append({'id': row['id'], 'image': row['image'], 'mask': row['mask'],
                        'label': int(row['label']), 'split': row.get('split', 'val'),
                        'map': arr, 'score': score, 'gt': gt})
    result = _score(runtime, 'd1', sidecar, category, prediction_file)
    result.update(model=run['model'], run_id=run['run_id'], config_sha256=run['config_sha256'],
                  d1_sidecar_sha256=run['d1_sidecar_sha256'],
                  predictions_sha256=run['predictions_sha256'])
    timing = {}
    for key in ('model_seconds', 'inference_seconds', 'end_to_end_seconds'):
        values = [r.get(key) for r in raw]
        if any(v is not None for v in values):
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0 for v in values):
                raise ValueError(f'incomplete or invalid {key} timing')
            timing[key] = {'mean': float(np.mean(values)), 'p50': float(np.percentile(values, 50)),
                           'p95': float(np.percentile(values, 95)), 'count': len(values)}
    result['timing'] = timing
    model_config = run.get('config', {}).get('model', {})
    result['synthetic_model'] = (run.get('config', {}).get('model_variant') == 'synthetic_test'
                                 or (isinstance(model_config, dict) and
                                     (model_config.get('synthetic') is True or model_config.get('name') == 'synthetic')))
    return result


def evaluate_d2(rows, original_view, prediction_file, category='metal_nut', *, model):
    """Evaluate a D2 supplementary run: maps on the original full frame.

    ``original_view`` is the original read-only view root; the category
    subdirectory is appended here, mirroring unified_eval.evaluate.
    """
    if category not in ('metal_nut', 'screw', 'cable', 'transistor', 'grid'):
        raise ValueError('unsupported category')
    if model != 'm2_anomalydino':
        raise ValueError('D2 is restricted to AnomalyDINO supplementary results')
    original_view = Path(original_view)
    raw, by_id = _load_maps_file(prediction_file)
    expected = [r for r in rows if r['split'] == 'val'] if rows and isinstance(rows[0].get('split'), str) else list(rows)
    if {r['id'] for r in expected} != set(by_id):
        raise ValueError('missing, duplicate, or extra sample IDs')
    runtime = []
    for row in expected:
        record = by_id[row['id']]
        if record.get('domain', 'd2') != 'd2':
            raise ValueError(f"non-D2 prediction in D2 evaluation: {row['id']}")
        if record.get('geometry') not in (None, 'full_image'):
            raise ValueError(f"only full-image geometry is valid in D2: {row['id']}")
        with Image.open(original_view / category / row['image']) as im:
            width, height = im.size
        arr = validate_d2_map(record['_array'], width, height)
        score = float(record['score'])
        if not np.isfinite(score):
            raise ValueError('non-finite score')
        if row['label']:
            with Image.open(original_view / category / row['mask']) as im:
                gt = np.asarray(im.convert('L')) > 0
                if im.size != (width, height):
                    raise ValueError(f"mask and image dimensions differ: {row['id']}")
            if not gt.any():
                raise ValueError(f"anomalous mask is empty: {row['id']}")
        else:
            gt = np.zeros((height, width), dtype=bool)
        runtime.append({'id': row['id'], 'image': row['image'], 'mask': row['mask'],
                        'label': int(row['label']), 'split': row.get('split', 'val'),
                        'map': arr, 'score': score, 'gt': gt})
    result = _score(runtime, 'd2', None, category, prediction_file)
    result['model'] = model
    return result


def _score(runtime, domain, sidecar, category, prediction_file):
    """Shared metric computation for a validated per-domain runtime list."""
    labels = [r['label'] for r in runtime]
    scores = [r['score'] for r in runtime]
    if set(labels) != {0, 1}:
        raise ValueError('both image classes are required')
    empty_crop = []
    per_image = []
    for r in runtime:
        positive = int(r['gt'].sum())
        both = bool(r['gt'].any() and not r['gt'].all())
        outside = bool(r['label'] and not r['gt'].any())
        if domain == 'd1' and outside:
            empty_crop.append(r['id'])
        per_image.append({'id': r['id'], 'label': r['label'], 'gt_positive_pixels': positive,
                          'pixel_auroc': float(roc_auc_score(r['gt'].ravel(), r['map'].ravel())) if both else None,
                          'pixel_ap': float(average_precision_score(r['gt'].ravel(), r['map'].ravel())) if both else None,
                          'anomaly_outside_domain_observation': outside})
    maps = [r['map'].astype(np.float32) for r in runtime]
    gts = [r['gt'] for r in runtime]
    truth = np.concatenate([g.ravel() for g in gts])
    pixels = np.concatenate([m.ravel() for m in maps])
    if truth.all() or not truth.any():
        raise ValueError('both pixel classes are required')
    regions = [(m, g) for m, g in zip(maps, gts) if g.any() and not g.all()]
    if not regions:
        raise ValueError('PRO requires at least one observed anomaly region')
    result = {
        'category': category,
        'image_auroc': float(roc_auc_score(labels, scores)),
        'image_ap': float(average_precision_score(labels, scores)),
        'pixel_auroc': float(roc_auc_score(truth, pixels)),
        'pixel_ap': float(average_precision_score(truth, pixels)),
        'aupro_30': float(aupro(maps, gts)),
        'count': len(runtime),
        'domain': domain,
        'map_geometry': 'd1_input_frame' if domain == 'd1' else 'full_image',
        'protocol_version': PROTOCOL_VERSION,
        'pixel_positive_total': int(truth.sum()),
        'per_image': per_image,
        'empty_crop_anomalies': empty_crop,
        'prediction_file': str(prediction_file),
    }
    if sidecar is not None:
        result['d1_view_schema'] = sidecar.get('schema')
        result['d1_view_manifest_sha256'] = sidecar.get('manifest_sha256')
        result['empty_crop_policy'] = 'image label unchanged; empty crop contributes background pixels and no PRO region'
        result['image_label_semantics'] = 'original image label; pixel GT restricted to the observed map domain'
    return result


def summarize_domains(per_category, categories, model):
    """Macro-average one model's per-category results; five-class and four-class."""
    if model not in RANKING_MODELS and model not in D2_SUPPLEMENTARY_MODELS:
        raise ValueError(f'unknown model {model}')
    if set(categories) != {'metal_nut', 'screw', 'cable', 'transistor', 'grid'} or set(per_category) != set(categories):
        raise ValueError('five complete categories required')
    metrics_input = {cat: value for cat, value in per_category.items()}
    return {
        'model': model,
        'macro': macro_average(metrics_input, METRICS, tuple(categories)),
        'macro_exclude_grid': macro_average(metrics_input, METRICS, tuple(c for c in categories if c != 'grid')),
    }
