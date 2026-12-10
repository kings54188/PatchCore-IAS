"""Domain evaluation tests: D1 no-second-crop, post-hoc-crop rejection, D2 supplementary, grid empty-GT."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from adrepro.domain_eval import evaluate_d1, evaluate_d2, summarize_domains


def build_d1_fixture(tmp_path, with_empty_crop=True):
    """Original view + derived D1 view + manifest rows for a synthetic grid category.

    Original images are 300x500 so geometry differs from 224x224. The D1 view is
    created with adrepro.domains.derive_d1_category for realism.
    """
    from adrepro.domains import derive_d1_category

    rng = np.random.default_rng(11)
    original = tmp_path / 'original' / 'grid'
    rows = []
    specs = [
        ('train/good/000.png', 'train', 0, 'good', None),
        ('test/good/000.png', 'val', 0, 'good', None),
        ('test/good/001.png', 'val', 0, 'good', None),
        ('test/bent/000.png', 'val', 1, 'bent', (100.0 / 300, 200.0 / 300)),  # inside the [16,240) crop box
    ]
    if with_empty_crop:
        specs.append(('test/glue/000.png', 'val', 1, 'glue', (0.0, 0.03)))  # entirely outside the crop box
    for image, split, label, defect, region in specs:
        p = original / image
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (500, 300, 3), dtype=np.uint8)).save(p)
        mask, mask_sha = '', ''
        if label:
            mask = f'ground_truth/{defect}/{Path(image).stem}_mask.png'
            m = original / mask
            m.parent.mkdir(parents=True, exist_ok=True)
            gt = np.zeros((500, 300), np.uint8)
            lo, hi = region
            gt[:, int(300 * lo):int(300 * hi)] = 255
            Image.fromarray(gt).save(m)
            mask_sha = hashlib.sha256(m.read_bytes()).hexdigest()
        rows.append({'category': 'grid', 'split': split, 'label': str(label), 'defect_type': defect,
                     'image': image, 'mask': mask, 'image_sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                     'mask_sha256': mask_sha})
    d1_root = tmp_path / 'd1'
    derive_d1_category(rows, original, d1_root / 'grid', manifest_sha256='a' * 64,
                       code_commit='b' * 40, code_dirty=False)
    return original, d1_root, [dict(r, id=r['image'], label=int(r['label'])) for r in rows if r['split'] == 'val'], rows


def write_predictions(tmp_path, runtime_rows, scores, map_values, domain, geometry=None, transform=None, name='predictions.json'):
    """Write prediction maps and a predictions.json; return its path."""
    if domain == 'd1':
        from adrepro.d1_inference import run_d1, canonical, sha
        lookup = {r['id']: (score, np.asarray(map_values[i], dtype=np.float32))
                  for i, (r, score) in enumerate(zip(runtime_rows, scores))}
        sidecar = json.loads((tmp_path / 'd1/grid/d1_view.json').read_text())
        values = iter([lookup.get(i, (0.0, np.zeros((224, 224), np.float32)))
                       for i in sidecar['val_images']])
        path = run_d1(tmp_path / 'd1/grid', tmp_path / 'pred-run', 'm1_efficientad',
                      {'fixture': True, 'model_variant': 'synthetic_test'}, lambda image: next(values))
        preds = json.loads(path.read_text())
        preds = [r for r in preds if r['id'] in lookup]
        for record in preds:
            if geometry is not None:
                record['geometry'] = geometry
            if transform is not None:
                record['transform'] = transform
        path.write_bytes(canonical(preds))
        run_path = path.parent / 'run.json'
        run = json.loads(run_path.read_text())
        run['predictions_sha256'] = sha(path.read_bytes())
        run_path.write_bytes(canonical(run))
        return path
    preds = []
    for index, (row, score) in enumerate(zip(runtime_rows, scores)):
        arr = np.asarray(map_values[index] if isinstance(map_values, (list, tuple)) else map_values)
        map_name = f'map-{index}.npy'
        np.save(tmp_path / map_name, arr.astype(np.float32), allow_pickle=False)
        preds.append({'id': row['id'], 'score': score, 'map': map_name, 'domain': domain,
                      'geometry': geometry if geometry is not None else domain and None or None})
        if transform is not None:
            preds[-1]['transform'] = transform
    path = tmp_path / name
    path.write_text(json.dumps(preds))
    return path


def good_maps(runtime_rows, n=224):
    """Anomaly maps that perfectly separate pixels: 1 inside GT, 0 elsewhere."""
    return [np.zeros((n, n), np.float32) for _ in runtime_rows]


def test_evaluate_d1_scores_and_empty_crop_protocol(tmp_path):
    original, d1_root, runtime, manifest_rows = build_d1_fixture(tmp_path, with_empty_crop=True)
    maps = []
    for row in runtime:
        base = np.zeros((224, 224), np.float32)
        if row['label']:
            gt = np.asarray(Image.open(d1_root / 'grid' / row['mask']).convert('L')) > 0
            base[gt] = 1.0
        maps.append(base)
    # perfect ranking: anomalies score high; empty-crop anomaly scores low but is still labeled anomalous
    scores = [0.9 if row['label'] and 'glue' not in row['id'] else (0.8 if row['label'] else 0.1) for row in runtime]
    path = write_predictions(tmp_path, runtime, scores, maps, domain='d1', geometry='d1_input_frame')
    result = evaluate_d1(runtime, d1_root, path, category='grid')
    assert result['domain'] == 'd1' and result['map_geometry'] == 'd1_input_frame'
    assert result['protocol_version'] == 'crop224-empty-gt-v4'
    assert result['category'] == 'grid'
    assert result['image_auroc'] == 1.0  # all anomalies above all normals
    assert result['empty_crop_anomalies'] == ['test/glue/000.png']
    empty = next(r for r in result['per_image'] if r['id'] == 'test/glue/000.png')
    assert empty['label'] == 1 and empty['pixel_auroc'] is None and empty['pixel_ap'] is None
    assert empty['anomaly_outside_domain_observation'] is True
    assert result['pixel_positive_total'] > 0
    assert 0 < result['aupro_30'] <= 1


def test_evaluate_d1_rejects_full_image_map(tmp_path):
    """A full-frame map (original 300x500) cannot masquerade as D1."""
    original, d1_root, runtime, _ = build_d1_fixture(tmp_path)
    maps = [np.zeros((500, 300), np.float32) for _ in runtime]
    scores = [0.5] * len(runtime)
    path = write_predictions(tmp_path, runtime, scores, maps, domain='d1', geometry='d1_input_frame')
    with pytest.raises(ValueError, match='D1 anomaly maps'):
        evaluate_d1(runtime, d1_root, path, category='grid')


def test_evaluate_d1_rejects_post_hoc_crop_transform(tmp_path):
    """A map computed on the full image and cropped afterwards must be rejected.

    The telltale sign is a transform dictionary whose original_wh is the original
    image size (or anything other than the 224x224 D1 frame).
    """
    from adrepro.patchcore_export import geometry

    original, d1_root, runtime, _ = build_d1_fixture(tmp_path)
    maps = [np.zeros((224, 224), np.float32) for _ in runtime]
    scores = [0.5] * len(runtime)
    path = write_predictions(tmp_path, runtime, scores, maps, domain='d1', geometry='d1_input_frame',
                             transform=geometry(300, 500))
    with pytest.raises(ValueError, match='post-hoc crop'):
        evaluate_d1(runtime, d1_root, path, category='grid')


def test_evaluate_d1_rejects_crop_geometry_tag(tmp_path):
    """Predictions tagged with the legacy center_crop_224 geometry are not D1 input-frame maps."""
    original, d1_root, runtime, _ = build_d1_fixture(tmp_path)
    maps = [np.zeros((224, 224), np.float32) for _ in runtime]
    scores = [0.5] * len(runtime)
    path = write_predictions(tmp_path, runtime, scores, maps, domain='d1', geometry='center_crop_224')
    with pytest.raises(ValueError, match='identity mismatch'):
        evaluate_d1(runtime, d1_root, path, category='grid')


def test_evaluate_d1_requires_both_image_classes(tmp_path):
    original, d1_root, runtime, _ = build_d1_fixture(tmp_path, with_empty_crop=False)
    maps = [np.zeros((224, 224), np.float32) for _ in runtime]
    # give normal images a nonzero map so both pixel classes exist
    for i, row in enumerate(runtime):
        if row['label'] == 0:
            maps[i] = np.zeros((224, 224), np.float32)
        else:
            maps[i][100:110, 100:110] = 1.0
    only_normals = [r for r in runtime if r['label'] == 0]
    path = write_predictions(tmp_path, only_normals, [0.1] * len(only_normals), maps[:len(only_normals)], domain='d1')
    with pytest.raises(ValueError, match='sample IDs'):
        evaluate_d1(only_normals, d1_root, path, category='grid')


def test_evaluate_d2_supplementary(tmp_path):
    original, d1_root, runtime, manifest_rows = build_d1_fixture(tmp_path)
    maps, scores = [], []
    for row in runtime:
        base = np.zeros((500, 300), np.float32)
        if row['label']:
            gt = np.asarray(Image.open(original / row['mask']).convert('L')) > 0
            base[gt] = 1.0
            scores.append(0.9)
        else:
            scores.append(0.1)
        maps.append(base)
    path = write_predictions(tmp_path, runtime, scores, maps, domain='d2', geometry='full_image')
    result = evaluate_d2(runtime, original.parent, path, category='grid', model='m2_anomalydino')
    assert result['domain'] == 'd2' and result['map_geometry'] == 'full_image'
    assert result['image_auroc'] == 1.0
    assert result['empty_crop_anomalies'] == []  # full-frame observation: no domain hole
    assert result['aupro_30'] > 0.99  # perfect pixel separation


def test_evaluate_d2_rejects_wrong_domain_map(tmp_path):
    original, d1_root, runtime, _ = build_d1_fixture(tmp_path)
    maps = [np.zeros((224, 224), np.float32) for _ in runtime]
    scores = [0.5] * len(runtime)
    path = write_predictions(tmp_path, runtime, scores, maps, domain='d2', geometry='full_image')
    with pytest.raises(ValueError, match='D2 anomaly maps'):
        evaluate_d2(runtime, original.parent, path, category='grid', model='m2_anomalydino')


def test_summarize_domains_macros():
    per_category = {
        'metal_nut': {'image_auroc': 1.0, 'image_ap': 1.0, 'pixel_auroc': 1.0, 'pixel_ap': 1.0, 'aupro_30': 1.0},
        'screw': {'image_auroc': 0.8, 'image_ap': 0.8, 'pixel_auroc': 0.8, 'pixel_ap': 0.8, 'aupro_30': 0.8},
        'cable': {'image_auroc': 0.6, 'image_ap': 0.6, 'pixel_auroc': 0.6, 'pixel_ap': 0.6, 'aupro_30': 0.6},
        'transistor': {'image_auroc': 0.4, 'image_ap': 0.4, 'pixel_auroc': 0.4, 'pixel_ap': 0.4, 'aupro_30': 0.4},
        'grid': {'image_auroc': 0.2, 'image_ap': 0.2, 'pixel_auroc': 0.2, 'pixel_ap': 0.2, 'aupro_30': 0.2},
    }
    for cat in ('metal_nut', 'screw', 'cable', 'transistor', 'grid'):
        got = summarize_domains(per_category, per_category, f'm0_patchcore')
        assert got['macro']['image_auroc'] == pytest.approx(0.6)
        assert got['macro_exclude_grid']['image_auroc'] == pytest.approx(0.7)
        break
    with pytest.raises(ValueError):
        summarize_domains(per_category, per_category, 'unknown_model')


@pytest.mark.parametrize('attack', ['original_input', 'wrong_input_hash', 'other_run', 'other_map', 'd2'])
def test_d1_rejects_mixed_run_provenance(tmp_path, attack):
    from adrepro.d1_inference import canonical, sha
    original, d1_root, rows, _ = build_d1_fixture(tmp_path)
    path = write_predictions(tmp_path, rows, [0.5] * len(rows), good_maps(rows), 'd1')
    records = json.loads(path.read_text())
    run_path = path.parent / 'run.json'
    run = json.loads(run_path.read_text())
    if attack == 'original_input':
        records[0]['input_sha256'] = sha((original / records[0]['id']).read_bytes())
    elif attack == 'wrong_input_hash':
        records[0]['input_sha256'] = '0' * 64
    elif attack == 'other_run':
        records[0]['run_id'] = '1' * 32
    elif attack == 'other_map':
        np.save(path.parent / records[0]['map'], np.ones((224, 224), np.float32))
    else:
        records[0]['domain'] = 'd2'
    path.write_bytes(canonical(records))
    run['predictions_sha256'] = sha(path.read_bytes())
    run_path.write_bytes(canonical(run))
    with pytest.raises(ValueError, match='identity mismatch|digest mismatch'):
        evaluate_d1(rows, d1_root, path, category='grid')


def test_d1_loader_passes_verified_pixels_to_predictor(tmp_path):
    from adrepro.d1_inference import run_d1
    _, root, rows, _ = build_d1_fixture(tmp_path)
    seen = []
    def predict(image):
        seen.append(np.asarray(image).copy())
        return 0.5, np.zeros((224, 224), np.float32)
    path = run_d1(root / 'grid', tmp_path / 'run', 'm1_efficientad', {'name': 'test'}, predict)
    records = json.loads(path.read_text())
    assert len(seen) == len(rows)
    for image, rec in zip(seen, records):
        with Image.open(root / 'grid' / rec['id']) as im:
            assert np.array_equal(image, np.asarray(im.convert('RGB')))
    with pytest.raises(FileExistsError):
        run_d1(root / 'grid', tmp_path / 'run', 'm1_efficientad', {'name': 'test'}, predict)


def test_efficientad_unregistered_job_cannot_enter_evaluation(tmp_path):
    from adrepro.d1_inference import run_d1
    _, root, rows, _ = build_d1_fixture(tmp_path)
    path = run_d1(root / 'grid', tmp_path / 'unregistered', 'm1_efficientad',
                  {'name': 'unsupported self-declared model'},
                  lambda image: (0.5, np.zeros((224, 224), np.float32)))
    with pytest.raises(ValueError, match='training job identity mismatch'):
        evaluate_d1(rows, root, path, category='grid')
