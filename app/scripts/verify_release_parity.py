"""Compare one saved validation prediction per category, without holdout access."""
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adrepro.system_inference import MANIFEST_SHA, FullShotPredictor, group_dir

SAMPLES = {
    'metal_nut': 'test/bent/005.png',
    'screw': 'test/good/003.png',
    'cable': 'test/bent_wire/002.png',
    'transistor': 'test/bent_lead/002.png',
    'grid': 'test/bent/002.png',
}

REFERENCE_ROOT = Path(sys.argv[1]).resolve(strict=True)

for category, sample in SAMPLES.items():
    group = REFERENCE_ROOT / group_dir(category).relative_to(ROOT)
    record = next(r for r in json.loads((group / 'predictions.json').read_text()) if r['id'] == sample)
    view = REFERENCE_ROOT / 'data/m0_d1_crop224_phase2' / category
    sidecar_path, image_path = view / 'd1_view.json', view / sample
    reference_path = group / record['map']
    if any(path.resolve() != path for path in (sidecar_path, image_path, reference_path)) or not reference_path.is_relative_to(group):
        raise ValueError('sample or reference path escaped its approved location')
    sidecar = json.loads(sidecar_path.read_text())
    if (sidecar['manifest_sha256'] != MANIFEST_SHA or sidecar['category'] != category
            or sample not in sidecar['val_images']
            or hashlib.sha256(image_path.read_bytes()).hexdigest() != sidecar['files'][sample]['derived_sha256']):
        raise ValueError('D1 sample identity or digest mismatch')
    predictor = FullShotPredictor(category)
    start = time.perf_counter()
    with Image.open(image_path) as image:
        _, result = predictor.predict(image, already_d1=True)
    reference = np.load(reference_path, allow_pickle=False)
    diff = result['smoothed'].astype(np.float64) - reference
    score_error = abs(result['image_score'] - record['score'])
    map_rmse = float(np.sqrt(np.mean(diff ** 2)))
    # Existing project CPU/GPU gate uses 1e-3 for both quantities; this is a
    # one-sample-per-class regression check, not a full formal matrix gate.
    if not (score_error <= 1e-3 and map_rmse <= 1e-3):
        raise AssertionError(f'{category}: saved prediction differs: {score_error=}, {map_rmse=}')
    print(json.dumps({'category': category, 'id': record['id'],
                      'load_seconds': predictor.load_seconds,
                      'inference_seconds': time.perf_counter() - start,
                      'score': result['image_score'], 'reference_score': record['score'],
                      'score_abs_error': score_error,
                      'map_rmse': map_rmse,
                      'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      'bank_sha256': predictor.bank_sha256}), flush=True)
