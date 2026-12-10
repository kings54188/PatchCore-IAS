"""Offline DINOv2 feature and FAISS primitives for D1 and D2 preparation.

Uses caller-supplied local architecture and strict local weights, never hub.load.
D2 uses right/bottom padding to preserve the complete image; this is a declared
variant of upstream's crop-to-patch-grid and must not be called native D2.
This module alone is not a complete experiment runner.
"""
from __future__ import annotations
import hashlib
import io
import math
from pathlib import Path, PurePosixPath
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from .domains import validate_d1_view
from .m0_bank import save_bank, load_bank


def load_local_backbone(model, path, expected_sha256, *, model_name):
    if model_name not in ('dinov2_vits14', 'synthetic_test'):
        raise ValueError('unsupported or undeclared DINO model')
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise ValueError('DINOv2 weights missing or symlinked')
    data = path.read_bytes(); actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256: raise ValueError('DINOv2 weight SHA256 mismatch')
    model.load_state_dict(torch.load(io.BytesIO(data), map_location='cpu', weights_only=True), strict=True)
    model.eval()
    model._adrepro_local_weights_sha256 = actual
    model._adrepro_model_name = model_name
    return actual


def prepare_image(image, domain, shorter_edge=448, patch_size=14):
    if domain not in ('d1', 'd2'): raise ValueError('invalid input domain')
    if not isinstance(image, Image.Image) or image.mode != 'RGB': raise ValueError('RGB image required')
    if domain == 'd1' and image.size != (224, 224): raise ValueError('D1 input must be 224x224')
    if shorter_edge != 448 or patch_size != 14: raise ValueError('expected DINOv2-S/14 448 configuration')
    width, height = image.size
    if min(width, height) <= 0: raise ValueError('invalid input size')
    if width <= height: rw, rh = shorter_edge, int(shorter_edge * height / width)
    else: rh, rw = shorter_edge, int(shorter_edge * width / height)
    img = image.resize((rw, rh), Image.Resampling.BICUBIC)
    raw = torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).permute(2, 0, 1).float().div(255)
    pad_right, pad_bottom = (-rw) % patch_size, (-rh) % patch_size
    if domain == 'd1' and (pad_right or pad_bottom): raise ValueError('unexpected D1 padding')
    raw = F.pad(raw, (0, pad_right, 0, pad_bottom), mode='replicate')
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    tensor = ((raw - mean) / std).unsqueeze(0)
    meta = {'domain': domain, 'original_wh': [width, height], 'resized_wh': [rw, rh],
            'padding_right_bottom': [pad_right, pad_bottom], 'padded_wh': [rw + pad_right, rh + pad_bottom],
            'grid_hw': [(rh + pad_bottom) // patch_size, (rw + pad_right) // patch_size],
            'geometry': 'resize-shorter-448-bicubic; pad-right-bottom-replicate-to-14; no-crop'}
    return tensor, meta


def extract_tokens(model, image, domain):
    tensor, meta = prepare_image(image, domain)
    device = next(model.parameters(), torch.empty(0)).device
    if device.type not in ('cpu', 'cuda'): raise ValueError('unsupported model device')
    tensor = tensor.to(device)
    model.eval()
    with torch.inference_mode():
        result = model.get_intermediate_layers(tensor)[0]
    features = result.detach().cpu().numpy()
    if features.ndim != 3 or features.shape[0] != 1: raise ValueError('expected batched patch tokens')
    features = np.ascontiguousarray(features[0], dtype=np.float32)
    expected_dim = getattr(model, '_adrepro_feature_dim', None)
    if features.ndim != 2 or features.shape[0] != math.prod(meta['grid_hw']) or not np.isfinite(features).all():
        raise ValueError('invalid patch tokens or grid')
    if expected_dim is not None and features.shape[1] != expected_dim:
        raise ValueError(f'feature dimension {features.shape[1]} != declared {expected_dim}')
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if (norms <= 1e-12).any(): raise ValueError('zero patch token cannot be normalized')
    return np.ascontiguousarray(features / norms, dtype=np.float32), meta


def build_bank(model, identity, reference_manifest, d1_category, source_category, output, *, rotation=False):
    """Build only from the verified reference identities in a prechecked plan."""
    domain = identity.get('domain'); refs = identity.get('references', [])
    shot = identity.get('shot')
    if (domain not in ('d1', 'd2') or shot not in (-1, 1, 4)
        or (shot == -1 and not refs) or (shot != -1 and len(refs) != shot)):
        raise ValueError('invalid domain or reference count')
    if (not identity.get('weights_sha256') or getattr(model, '_adrepro_local_weights_sha256', None) != identity.get('weights_sha256')
        or getattr(model, '_adrepro_model_name', None) != identity.get('model_name')):
        raise ValueError('backbone weights identity mismatch')
    ref_file = Path(reference_manifest)
    if ref_file.is_symlink() or not ref_file.is_file(): raise ValueError('reference manifest missing or symlink')
    ref_bytes = ref_file.read_bytes()
    if hashlib.sha256(ref_bytes).hexdigest() != identity.get('reference_manifest_sha256'):
        raise ValueError('reference manifest hash mismatch')
    import json
    frozen_refs = json.loads(ref_bytes)
    if (frozen_refs.get('category') != identity.get('category') or frozen_refs.get('shot') != shot
        or frozen_refs.get('reference_seed') != identity.get('reference_seed')
        or frozen_refs.get('manifest_sha256') != identity.get('frozen_manifest_sha256')
        or len(frozen_refs.get('references', [])) != len(refs)):
        raise ValueError('reference manifest identity mismatch')
    side = validate_d1_view(d1_category); root = Path(d1_category); source = Path(source_category)
    if source.is_symlink() or not source.is_dir(): raise ValueError('invalid original source category')
    if side['category'] != identity.get('category'): raise ValueError('category mismatch')
    if side.get('manifest_sha256') != identity.get('frozen_manifest_sha256'): raise ValueError('frozen manifest mismatch')
    if hashlib.sha256((root / 'd1_view.json').read_bytes()).hexdigest() != identity.get('d1_sidecar_sha256'):
        raise ValueError('D1 sidecar mismatch')
    features = []
    if len({r['path'] for r in refs}) != len(refs): raise ValueError('duplicate references')
    for order, (ref, frozen_ref) in enumerate(zip(refs, frozen_refs['references'])):
        relative = PurePosixPath(ref['path'])
        if relative.is_absolute() or '..' in relative.parts or len(relative.parts) != 3 or relative.parts[:2] != ('train', 'good'):
            raise ValueError('unsafe reference path')
        member = side['files'].get(str(relative), {})
        if (frozen_ref.get('order') != order or frozen_ref.get('path') not in (str(relative), f"{identity['category']}/{relative}")
            or frozen_ref.get('sha256') != ref['source_sha256'] or member.get('source_sha256') != ref['source_sha256']
            or member.get('derived_sha256') != ref['d1_sha256']):
            raise ValueError('reference and D1 identity mismatch')
        original = source / str(relative); derived = root / str(relative)
        for path, expected in ((original, ref['source_sha256']), (derived, ref['d1_sha256'])):
            parent = source if path == original else root
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(parent.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('reference file hash mismatch')
        data = (derived if domain == 'd1' else original).read_bytes()
        expected = ref['d1_sha256'] if domain == 'd1' else ref['source_sha256']
        if hashlib.sha256(data).hexdigest() != expected: raise ValueError('reference changed')
        with Image.open(io.BytesIO(data)) as im:
            image = im.convert('RGB')
        variants = [image]
        if rotation:
            from .anomalydino_core import augment_reference
            variants = augment_reference(image)
        for variant in variants:
            if not isinstance(variant, Image.Image):
                variant = Image.fromarray(variant)
            tokens, _ = extract_tokens(model, variant, domain)
            features.append(tokens)
    bank = np.ascontiguousarray(np.concatenate(features), dtype=np.float32)
    return save_bank(output, bank, identity, {'references': len(refs), 'normalized': True,
                                              'metric': 'L2_normalized/2', 'rotation': bool(rotation),
                                              'rotation_count': 8 if rotation else 1})


def predict(model, image, domain, bank_dir, identity, *, faiss_backend='cpu'):
    import faiss
    if identity.get('domain') != domain: raise ValueError('bank domain mismatch')
    if (not identity.get('weights_sha256') or getattr(model, '_adrepro_local_weights_sha256', None) != identity.get('weights_sha256')
        or getattr(model, '_adrepro_model_name', None) != identity.get('model_name')):
        raise ValueError('backbone weights identity mismatch')
    bank, meta = load_bank(bank_dir, identity)
    tokens, geo = extract_tokens(model, image, domain)
    if bank.shape[1] != tokens.shape[1]: raise ValueError('feature dimension mismatch')
    faiss.normalize_L2(bank); faiss.normalize_L2(tokens)
    if faiss_backend == 'gpu':
        if not hasattr(faiss, 'StandardGpuResources') or not hasattr(faiss, 'GpuIndexFlatL2'):
            raise RuntimeError('FAISS GPU unavailable; refusing CPU fallback')
        resources = faiss.StandardGpuResources()
        index = faiss.GpuIndexFlatL2(resources, bank.shape[1])
    elif faiss_backend == 'cpu':
        index = faiss.IndexFlatL2(bank.shape[1])
    else:
        raise ValueError('invalid FAISS backend')
    index.add(bank)
    dist, neighbors = index.search(tokens, 1)
    distances = dist[:, 0] / 2.0
    if (neighbors < 0).any() or not np.isfinite(distances).all(): raise ValueError('invalid FAISS result')
    count = max(1, int(len(distances) * .01))
    score = float(np.sort(distances)[-count:].mean())
    import cv2
    grid = distances.reshape(geo['grid_hw'])
    if geo['padding_right_bottom'] == [0, 0]:
        amap = cv2.resize(grid, tuple(geo['original_wh']), interpolation=cv2.INTER_LINEAR)
    else:
        padded = cv2.resize(grid, tuple(geo['padded_wh']), interpolation=cv2.INTER_LINEAR)
        rw, rh = geo['resized_wh']; observed = padded[:rh, :rw]
        amap = cv2.resize(observed, tuple(geo['original_wh']), interpolation=cv2.INTER_LINEAR)
    amap = gaussian_filter(amap, sigma=4)
    if not np.isfinite(score) or not np.isfinite(amap).all(): raise ValueError('invalid anomaly result')
    return {'score': score, 'map': amap, 'patch_distances': grid, 'neighbors': neighbors,
            'geometry': geo, 'bank_sha256': meta['bank_file_sha256'], 'metric': 'L2_normalized/2',
            'faiss_backend': faiss_backend,
            'image_score_definition': 'mean top 1% patch distances; max when fewer than 100'}


def run_d1_predictions(model, identity, d1_category, group, *, faiss_backend='cpu', synchronize=None, telemetry=None):
    """Use a prebuilt D1 bank to publish a D1 prediction bundle for evaluation."""
    import time
    from .d1_inference import run_d1
    group = Path(group)
    if group.is_symlink() or not group.is_dir() or identity.get('domain') != 'd1':
        raise ValueError('existing D1 group required')
    refs = group / 'references.json'
    if refs.is_symlink() or not refs.is_file() or hashlib.sha256(refs.read_bytes()).hexdigest() != identity.get('reference_manifest_sha256'):
        raise ValueError('group reference manifest mismatch')
    _, meta = load_bank(group / 'bank', identity)
    import faiss
    backend = 'gpu' if faiss_backend == 'gpu' else 'cpu'
    config = {'run_identity': identity, 'bank_sha256': meta['bank_file_sha256'],
              'weights_sha256': identity['weights_sha256'], 'upstream_commit': 'b9d1c2648e3a5247437d4d953d907a8f3d994457',
              'model_variant': identity['model_name'], 'preprocess': 'D1 RGB 224 -> bicubic 448, no crop',
              'rotation': bool(identity.get('rotation', False)),
              'faiss': 'gpu_GpuIndexFlatL2' if backend == 'gpu' else 'cpu_IndexFlatL2',
              'backend': backend, 'faiss_version': faiss.__version__, 'metric': 'L2_normalized/2', 'k': 1,
              'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'model_bytes': getattr(model, '_adrepro_weights_bytes', None),
              'source_sha256': _adapter_source_hashes()}
    def infer(image):
        sync = synchronize or (lambda: None)
        sync(); started = time.perf_counter()
        out = predict(model, image, 'd1', group / 'bank', identity, faiss_backend=faiss_backend)
        sync(); elapsed = time.perf_counter() - started
        return out['score'], out['map'], elapsed
    return run_d1(d1_category, group / 'inference', 'm2_anomalydino', config, infer,
                  synchronize=synchronize, telemetry=telemetry)


def _adapter_source_hashes():
    from pathlib import Path
    root = Path(__file__).resolve().parent
    names = ('anomalydino_offline.py', 'd1_inference.py', 'm0_bank.py', 'domains.py')
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}


def _frozen_rows(manifest, identity):
    import csv
    path = Path(manifest)
    if path.is_symlink() or not path.is_file(): raise ValueError('invalid frozen manifest')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != identity.get('frozen_manifest_sha256'):
        raise ValueError('frozen manifest mismatch')
    all_rows = list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline='')))
    if not all_rows or any(r['split'] not in ('train', 'val') for r in all_rows):
        raise ValueError('manifest contains unauthorized split')
    return [r for r in all_rows if r['category'] == identity['category']]


def run_d2_predictions(model, identity, source_category, manifest, group, *, faiss_backend='cpu', synchronize=None, telemetry=None):
    """Predict frozen full-frame rows into a new D2 bundle; no directory enumeration."""
    import json
    import time
    import uuid
    from .d1_inference import canonical, sha
    source = Path(source_category); group = Path(group)
    if identity.get('domain') != 'd2' or group.is_symlink() or not group.is_dir():
        raise ValueError('existing D2 group required')
    if source.is_symlink() or not source.is_dir(): raise ValueError('invalid original source category')
    ref_file = group / 'references.json'
    if ref_file.is_symlink() or not ref_file.is_file() or sha(ref_file.read_bytes()) != identity.get('reference_manifest_sha256'):
        raise ValueError('D2 reference manifest mismatch')
    _, bank_meta = load_bank(group / 'bank', identity)
    rows = _frozen_rows(manifest, identity)
    expected = [r for r in rows if r['split'] == 'val']
    if not expected or len({r['image'] for r in expected}) != len(expected):
        raise ValueError('invalid D2 validation rows')
    out = group / 'inference-d2'
    if out.exists() or out.is_symlink(): raise FileExistsError('D2 output already exists')
    out.mkdir(exist_ok=False); run_id = uuid.uuid4().hex; records = []
    for i, row in enumerate(expected):
        rel = PurePosixPath(row['image']); path = source / str(rel)
        if rel.is_absolute() or '..' in rel.parts or path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError('unsafe D2 source path')
        data = path.read_bytes()
        if sha(data) != row['image_sha256']: raise ValueError('D2 source image hash mismatch')
        with Image.open(io.BytesIO(data)) as image:
            sync = synchronize or (lambda: None)
            sync(); started = time.perf_counter()
            result = predict(model, image.convert('RGB'), 'd2', group / 'bank', identity, faiss_backend=faiss_backend)
            sync(); model_seconds = time.perf_counter() - started
        name = f'map-{i:06}.npy'; target = out / name
        with target.open('xb') as f: np.save(f, np.asarray(result['map']), allow_pickle=False)
        records.append({'id': row['image'], 'score': result['score'], 'domain': 'd2', 'geometry': 'full_image',
                        'input_sha256': row['image_sha256'], 'run_id': run_id, 'map': name,
                        'map_sha256': sha(target.read_bytes()), 'input_geometry': result['geometry'],
                        'model_seconds': model_seconds})
    pred_file = out / 'predictions.json'; pred_file.write_bytes(canonical(records))
    run = {'schema': 'anomalydino-d2-run-v1', 'run_id': run_id, 'domain': 'd2', 'model': 'm2_anomalydino',
           'identity': identity, 'bank_sha256': bank_meta['bank_file_sha256'], 'predictions_sha256': sha(pred_file.read_bytes()),
           'upstream_commit': 'b9d1c2648e3a5247437d4d953d907a8f3d994457', 'metric': 'L2_normalized/2', 'k': 1,
           'geometry_variant': 'resize-shorter-448-bicubic; pad-right-bottom-replicate-to-14; no-crop',
           'rotation': bool(identity.get('rotation', False)),
           'faiss': 'gpu_GpuIndexFlatL2' if faiss_backend == 'gpu' else 'cpu_IndexFlatL2',
           'backend': 'gpu' if faiss_backend == 'gpu' else 'cpu',
           'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           'model_bytes': getattr(model, '_adrepro_weights_bytes', None),
           'source_sha256': _adapter_source_hashes()}
    if telemetry is not None: run['runtime'] = telemetry()
    (out / 'run.json').write_bytes(canonical(run))
    return pred_file


def evaluate_d2_verified(manifest, source_category, predictions, category):
    """Verify D2 source, run, references and bank, then call shared evaluation."""
    import json
    from .d1_inference import sha
    from .domain_eval import evaluate_d2
    source, pred = Path(source_category), Path(predictions)
    if pred.name != 'predictions.json' or pred.is_symlink(): raise ValueError('invalid D2 predictions')
    run_path = pred.parent / 'run.json'
    if run_path.is_symlink() or not run_path.is_file(): raise ValueError('missing D2 run record')
    run = json.loads(run_path.read_bytes()); ident = run.get('identity', {})
    if (run.get('schema') != 'anomalydino-d2-run-v1' or run.get('domain') != 'd2'
        or run.get('model') != 'm2_anomalydino' or ident.get('domain') != 'd2' or ident.get('category') != category
        or run.get('predictions_sha256') != sha(pred.read_bytes()) or run.get('metric') != 'L2_normalized/2'):
        raise ValueError('D2 run identity mismatch')
    group = pred.parent.parent; _, bank_meta = load_bank(group / 'bank', ident)
    if run.get('bank_sha256') != bank_meta['bank_file_sha256']:
        raise ValueError('D2 bank identity mismatch')
    refs = group / 'references.json'
    if refs.is_symlink() or not refs.is_file() or sha(refs.read_bytes()) != ident.get('reference_manifest_sha256'):
        raise ValueError('D2 references mismatch')
    rows = _frozen_rows(manifest, ident)
    records = json.loads(pred.read_bytes()); by_id = {r['image']: r for r in rows if r['split'] == 'val'}
    if len(records) != len(by_id) or {r['id'] for r in records} != set(by_id):
        raise ValueError('D2 sample IDs mismatch')
    for record in records:
        row = by_id[record['id']]; rel = PurePosixPath(record['id']); path = source / str(rel)
        mp = pred.parent / record['map']
        if (rel.is_absolute() or '..' in rel.parts or not path.resolve().is_relative_to(source.resolve()) or path.is_symlink()
            or record.get('domain') != 'd2' or record.get('geometry') != 'full_image' or record.get('run_id') != run.get('run_id')
            or record.get('input_sha256') != row['image_sha256'] or sha(path.read_bytes()) != row['image_sha256']
            or mp.is_symlink() or not mp.resolve().is_relative_to(pred.parent.resolve()) or sha(mp.read_bytes()) != record.get('map_sha256')):
            raise ValueError('D2 source or output identity mismatch')
        if row['mask']:
            mr = PurePosixPath(row['mask']); mask = source / str(mr)
            if (mr.is_absolute() or '..' in mr.parts or mask.is_symlink() or not mask.resolve().is_relative_to(source.resolve())
                or sha(mask.read_bytes()) != row['mask_sha256']):
                raise ValueError('D2 mask identity mismatch')
    runtime = [dict(r, id=r['image'], label=int(r['label'])) for r in rows if r['split'] == 'val']
    result = evaluate_d2(runtime, source.parent, pred, category=category, model='m2_anomalydino')
    result['synthetic_model'] = ident.get('model_name') == 'synthetic_test'
    return result
