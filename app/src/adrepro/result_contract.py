"""Strict comparison contract for D1 results; D2 remains supplementary."""
from __future__ import annotations
import math
from .aggregate import macro_average

CATEGORIES = ('metal_nut', 'screw', 'cable', 'transistor', 'grid')
MODELS = ('m0_patchcore', 'm1_efficientad', 'm2_anomalydino')
METRICS = ('image_auroc', 'image_ap', 'pixel_auroc', 'pixel_ap', 'aupro_30')
PROTOCOL = 'crop224-empty-gt-v4'


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_result(row):
    if not isinstance(row, dict) or row.get('model') not in MODELS or row.get('category') not in CATEGORIES:
        raise ValueError('invalid model or category')
    if row.get('synthetic_model') is True: raise ValueError('synthetic result cannot enter comparison')
    domain = row.get('domain')
    if domain not in ('d1', 'd2') or (domain == 'd2' and row['model'] != 'm2_anomalydino'):
        raise ValueError('invalid input domain for model')
    if row.get('protocol_version') != PROTOCOL: raise ValueError('protocol mismatch')
    for name in METRICS:
        x = row.get('metrics', {}).get(name)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or not 0 <= x <= 1:
            raise ValueError(f'missing or invalid {name}')
    identity = row.get('identity', {})
    for name in ('input_manifest_sha256', 'weights_sha256', 'model_config_sha256', 'code_sha256'):
        if not _sha(identity.get(name)): raise ValueError(f'missing or invalid {name}')
    if domain == 'd1' and not _sha(identity.get('d1_sidecar_sha256')): raise ValueError('D1 sidecar identity required')
    if not isinstance(identity.get('input_geometry'), dict) or not identity['input_geometry']:
        raise ValueError('input geometry required')
    if row.get('regime') not in ('fullshot', 'fewshot'): raise ValueError('invalid experiment regime')
    if row['regime'] == 'fewshot':
        if row.get('shot') not in (1, 4) or row.get('reference_seed') not in (0, 1, 2) or not _sha(identity.get('reference_manifest_sha256')):
            raise ValueError('few-shot reference identity required')
    resources = row.get('resources', {})
    for name in ('model_bytes', 'reference_count'):
        n = resources.get(name)
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0: raise ValueError(f'invalid {name}')
    bank = resources.get('bank_bytes')
    if isinstance(bank, bool) or not isinstance(bank, int) or bank < 0: raise ValueError('invalid bank_bytes')
    if bank > 0 and not _sha(identity.get('bank_sha256')): raise ValueError('bank identity required')
    for name in ('model_mean_seconds', 'model_p50_seconds', 'model_p95_seconds',
                 'end_to_end_mean_seconds', 'end_to_end_p50_seconds', 'end_to_end_p95_seconds'):
        x = resources.get(name)
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
            raise ValueError(f'invalid {name}')
    if (resources['model_p50_seconds'] > resources['model_p95_seconds']
        or resources['end_to_end_p50_seconds'] > resources['end_to_end_p95_seconds']):
        raise ValueError('invalid latency percentile order')
    peak = resources.get('gpu_peak_bytes')
    if peak is not None and (isinstance(peak, bool) or not isinstance(peak, int) or peak < 0):
        raise ValueError('invalid GPU peak')
    if not isinstance(resources.get('gpu_memory_scope'), str) or not resources['gpu_memory_scope']:
        raise ValueError('GPU memory scope or unavailability reason required')
    return row


def compare_d1(rows):
    """Require complete three-model/five-category same-domain comparisons."""
    result = {}
    for row in rows:
        validate_result(row)
        if row['domain'] != 'd1': raise ValueError('D2 cannot enter D1 ranking')
        key = (row['model'], row['category'])
        if key in result: raise ValueError('duplicate model/category')
        result[key] = row
    expected = {(m, c) for m in MODELS for c in CATEGORIES}
    if set(result) != expected: raise ValueError('complete three-model five-category matrix required')
    if len({r['regime'] for r in result.values()}) != 1: raise ValueError('mixed experiment regimes')
    if next(iter(result.values()))['regime'] == 'fewshot':
        if len({(r['shot'], r['reference_seed']) for r in result.values()}) != 1:
            raise ValueError('mixed few-shot settings')
        for c in CATEGORIES:
            if result[('m0_patchcore', c)]['identity']['reference_manifest_sha256'] != result[('m2_anomalydino', c)]['identity']['reference_manifest_sha256']:
                raise ValueError(f'PatchCore/AnomalyDINO references differ: {c}')
    for c in CATEGORIES:
        if len({result[(m, c)]['identity']['d1_sidecar_sha256'] for m in MODELS}) != 1:
            raise ValueError(f'D1 view mismatch: {c}')
    out = {}
    for model in MODELS:
        per = {c: result[(model, c)]['metrics'] for c in CATEGORIES}
        out[model] = {'five_class_disclosure': macro_average(per, METRICS, CATEGORIES),
                      'four_class_comparison': macro_average(per, METRICS, [c for c in CATEGORIES if c != 'grid'])}
    return {'domain': 'd1', 'protocol_version': PROTOCOL, 'models': out,
            'ranking_policy': 'four-class comparison; grid image AUROC disclosed only'}


def from_patchcore_group(report):
    """Convert a completed Phase 2/3 PatchCore group without fabricating metrics."""
    import hashlib
    import json
    if report.get('status') != 'complete': raise ValueError('group is not complete')
    ident = report.get('identity', {}); data = report.get('metrics', {})
    config = ident.get('model_config', {}); sources = config.get('source_sha256')
    if not isinstance(sources, dict) or not sources or any(not _sha(v) for v in sources.values()):
        raise ValueError('recorded source hashes required')
    canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    runtime = data.get('runtime', {}); backend = runtime.get('backend')
    if backend == 'cpu':
        peak, scope = None, 'CPU run; GPU memory not measured'
    elif backend == 'gpu':
        peak, scope = runtime.get('torch_peak_allocated_bytes'), runtime.get('gpu_memory_scope')
        if peak is None or not scope: raise ValueError('missing GPU memory observation')
    else:
        raise ValueError('missing backend telemetry')
    references = ident.get('references', [])
    if len(references) != ident.get('shot'): raise ValueError('reference count mismatch')
    row = {'model': 'm0_patchcore', 'category': ident['category'], 'domain': ident['domain'],
           'synthetic_model': data.get('synthetic_model', False),
           'protocol_version': ident['protocol_version'], 'regime': ident['experiment'],
           'shot': ident['shot'], 'reference_seed': ident['reference_seed'],
           'metrics': {name: data.get(name) for name in METRICS},
           'identity': {'input_manifest_sha256': ident['frozen_manifest_sha256'],
                        'd1_sidecar_sha256': ident['d1_sidecar_sha256'],
                        'weights_sha256': ident['weights_sha256'], 'bank_sha256': ident['bank_sha256'],
                        'reference_manifest_sha256': ident['reference_manifest_sha256'],
                        'model_config_sha256': hashlib.sha256(canonical(config)).hexdigest(),
                        'code_sha256': hashlib.sha256(canonical(sources)).hexdigest(),
                        'input_geometry': {'domain': 'd1', 'input_wh': [224, 224], 'spatial_resampling': 'none'}},
           'resources': {'model_bytes': data.get('weights_bytes'), 'bank_bytes': data.get('bank_bytes'),
                         'reference_count': len(references), 'model_mean_seconds': data.get('model_mean_seconds'),
                         'model_p50_seconds': data.get('model_p50_seconds'), 'model_p95_seconds': data.get('model_p95_seconds'),
                         'end_to_end_mean_seconds': data.get('end_to_end_mean_seconds'),
                         'end_to_end_p50_seconds': data.get('end_to_end_p50_seconds'),
                         'end_to_end_p95_seconds': data.get('end_to_end_p95_seconds'),
                         'gpu_peak_bytes': peak, 'gpu_memory_scope': scope}}
    return validate_result(row)


def from_efficientad_run(prediction_file, d1_category, manifest_file):
    """Re-evaluate a formal EfficientAD job and convert verified files to D1 contract.

    ``model_bytes`` is a separately serialized inference state_dict, not the
    training checkpoint (which also includes optimizer and RNG state).
    """
    import csv
    import hashlib
    import json
    from pathlib import Path
    from .d1_inference import canonical, verify_d1_run
    from .domain_eval import evaluate_d1
    from .domains import validate_d1_view

    category_dir, prediction_file, manifest_file = Path(d1_category), Path(prediction_file), Path(manifest_file)
    side = validate_d1_view(category_dir)
    run = verify_d1_run(category_dir, prediction_file, side)
    config = run['config']
    if run['model'] != 'm1_efficientad' or config.get('model_variant') != 'efficientad_s':
        raise ValueError('formal verified EfficientAD run required')
    job = config['job']; ident = job['job_identity']
    if ident.get('purpose') != 'formal' or ident.get('target_steps') != 70000:
        raise ValueError('formal 70000-step EfficientAD job required')
    manifest_data = manifest_file.read_bytes()
    if hashlib.sha256(manifest_data).hexdigest() != ident['manifest_sha256']:
        raise ValueError('frozen manifest mismatch')
    import io
    rows = list(csv.DictReader(io.StringIO(manifest_data.decode('utf-8-sig'), newline='')))
    if any(r.get('split') not in ('train', 'val') for r in rows):
        raise ValueError('unauthorized manifest split')
    val = [dict(r, id=r['image'], label=int(r['label'])) for r in rows
           if r['category'] == side['category'] and r['split'] == 'val']
    data = evaluate_d1(val, category_dir, prediction_file, category=side['category'])
    runtime = run['runtime']; backend = runtime['backend']
    if backend == 'cpu': peak, scope = None, 'CPU run; GPU memory not measured'
    elif backend == 'gpu':
        peak, scope = runtime.get('torch_peak_allocated_bytes'), runtime.get('gpu_memory_scope')
        if peak is None or not scope: raise ValueError('missing GPU memory observation')
    else: raise ValueError('invalid backend')
    timing = data['timing']
    if set(timing) != {'model_seconds', 'inference_seconds', 'end_to_end_seconds'}:
        raise ValueError('complete timed predictions required')
    split = json.loads((Path(job['job_dir']) / 'split.json').read_bytes())['split']
    sources = config['source_sha256']
    result = {'model': 'm1_efficientad', 'category': side['category'], 'domain': 'd1',
              'synthetic_model': False, 'protocol_version': side['protocol_version'], 'regime': 'fullshot',
              'metrics': {name: data.get(name) for name in METRICS},
              'identity': {'input_manifest_sha256': ident['manifest_sha256'], 'd1_sidecar_sha256': job['d1_sidecar_sha256'],
                           'weights_sha256': config['model_sha256'], 'teacher_sha256': ident['teacher_sha256'],
                           'checkpoint_sha256': job['checkpoint_sha256'],
                           'model_config_sha256': run['config_sha256'],
                           'code_sha256': hashlib.sha256(canonical(sources)).hexdigest(),
                           'input_geometry': {'domain': 'd1', 'input_wh': [224, 224],
                                              'model_wh': [256, 256], 'resize': 'bilinear'}},
              'resources': {'model_bytes': config['model_bytes'], 'bank_bytes': 0,
                            'reference_count': len(split['train']),
                            'model_mean_seconds': timing['model_seconds']['mean'],
                            'model_p50_seconds': timing['model_seconds']['p50'],
                            'model_p95_seconds': timing['model_seconds']['p95'],
                            'inference_mean_seconds': timing['inference_seconds']['mean'],
                            'end_to_end_mean_seconds': timing['end_to_end_seconds']['mean'],
                            'end_to_end_p50_seconds': timing['end_to_end_seconds']['p50'],
                            'end_to_end_p95_seconds': timing['end_to_end_seconds']['p95'],
                            'gpu_peak_bytes': peak, 'gpu_memory_scope': scope},
              'notes': ['EfficientAD is trained on the normal training partition; it is not a few-shot reference bank.',
                        'Model file is an inference state_dict; checkpoint includes additional training state.']}
    return validate_result(result)


def from_anomalydino_run(prediction_file, d1_category, manifest_file):
    """Convert a verified D1 AnomalyDINO run to the shared result contract.

    Real-model identity is required (``dinov2_vits14``); synthetic runs are
    rejected.  D1 only; D2 remains supplementary and never enters this contract.
    """
    import csv
    import hashlib
    import io
    import json
    from pathlib import Path
    from .d1_inference import canonical, verify_d1_run
    from .domain_eval import evaluate_d1
    from .domains import validate_d1_view

    category_dir, prediction_file, manifest_file = Path(d1_category), Path(prediction_file), Path(manifest_file)
    side = validate_d1_view(category_dir)
    run = verify_d1_run(category_dir, prediction_file, side)
    config = run.get('config', {})
    if run.get('model') != 'm2_anomalydino' or config.get('model_variant') != 'dinov2_vits14':
        raise ValueError('formal dinov2_vits14 AnomalyDINO run required')
    if config.get('upstream_commit') != 'b9d1c2648e3a5247437d4d953d907a8f3d994457':
        raise ValueError('unexpected AnomalyDINO upstream commit')
    if config.get('faiss') not in ('cpu_IndexFlatL2', 'gpu_GpuIndexFlatL2') or config.get('k') != 1:
        raise ValueError('invalid AnomalyDINO FAISS/K configuration')
    ident = config.get('run_identity')
    if not isinstance(ident, dict) or ident.get('domain') != 'd1' or ident.get('category') != side['category']:
        raise ValueError('D1 AnomalyDINO identity required')
    shot = ident.get('shot')
    if shot not in (-1, 1, 4) or len(ident.get('references', [])) < 1:
        raise ValueError('invalid AnomalyDINO reference identity')
    manifest_data = manifest_file.read_bytes()
    if hashlib.sha256(manifest_data).hexdigest() != ident.get('frozen_manifest_sha256'):
        raise ValueError('frozen manifest mismatch')
    rows = list(csv.DictReader(io.StringIO(manifest_data.decode('utf-8-sig'), newline='')))
    if any(row.get('split') not in ('train', 'val') for row in rows):
        raise ValueError('unauthorized manifest split')
    val = [dict(row, id=row['image'], label=int(row['label'])) for row in rows
           if row['category'] == side['category'] and row['split'] == 'val']
    data = evaluate_d1(val, category_dir, prediction_file, category=side['category'])
    timing = data.get('timing', {})
    if set(timing) != {'model_seconds', 'inference_seconds', 'end_to_end_seconds'}:
        raise ValueError('complete timed AnomalyDINO predictions required')
    runtime = run.get('runtime', {})
    backend = config.get('backend')
    if backend not in ('cpu', 'gpu') or runtime.get('backend') != backend:
        raise ValueError('AnomalyDINO backend identity mismatch')
    if backend == 'cpu':
        peak, scope = None, 'CPU run; GPU memory not measured'
    else:
        peak = runtime.get('torch_peak_allocated_bytes')
        scope = runtime.get('gpu_memory_scope')
        if (peak is None or not scope or not runtime.get('gpu_name') or not runtime.get('cuda_version')):
            raise ValueError('missing AnomalyDINO GPU runtime evidence')
    model_bytes = config.get('model_bytes')
    if isinstance(model_bytes, bool) or not isinstance(model_bytes, int) or model_bytes <= 0:
        raise ValueError('recorded model size required')
    bank_bytes = (prediction_file.parent.parent / 'bank/bank.npy').stat().st_size
    sources = config.get('source_sha256')
    if not isinstance(sources, dict) or not sources or any(not _sha(value) for value in sources.values()):
        raise ValueError('recorded source hashes required')
    row = {
        'model': 'm2_anomalydino', 'category': side['category'], 'domain': 'd1',
        'synthetic_model': False, 'protocol_version': side['protocol_version'],
        'regime': ident.get('experiment'), 'shot': shot, 'reference_seed': ident.get('reference_seed'),
        'metrics': {name: data.get(name) for name in METRICS},
        'identity': {
            'input_manifest_sha256': ident['frozen_manifest_sha256'],
            'd1_sidecar_sha256': ident['d1_sidecar_sha256'],
            'weights_sha256': config['weights_sha256'],
            'bank_sha256': config['bank_sha256'],
            'reference_manifest_sha256': ident['reference_manifest_sha256'],
            'model_config_sha256': run['config_sha256'],
            'code_sha256': hashlib.sha256(canonical(sources)).hexdigest(),
            'input_geometry': {'domain': 'd1', 'input_wh': [224, 224],
                               'model_wh': [448, 448], 'resize': 'bicubic shorter edge; no crop'},
        },
        'resources': {
            'model_bytes': model_bytes, 'bank_bytes': bank_bytes,
            'reference_count': len(ident['references']),
            'model_mean_seconds': timing['model_seconds']['mean'],
            'model_p50_seconds': timing['model_seconds']['p50'],
            'model_p95_seconds': timing['model_seconds']['p95'],
            'inference_mean_seconds': timing['inference_seconds']['mean'],
            'end_to_end_mean_seconds': timing['end_to_end_seconds']['mean'],
            'end_to_end_p50_seconds': timing['end_to_end_seconds']['p50'],
            'end_to_end_p95_seconds': timing['end_to_end_seconds']['p95'],
            'gpu_peak_bytes': peak, 'gpu_memory_scope': scope,
        },
        'notes': ['AnomalyDINO uses a 448 shorter-edge DINOv2-S/14 patch bank; D1 input is 224x224.',
                  'D2 is supplementary and is not converted into this D1 contract.'],
    }
    return validate_result(row)
