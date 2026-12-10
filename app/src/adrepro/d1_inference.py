"""Controlled D1 input loader and auditable prediction bundle.

The predictor is trusted code: hashes detect accidental mixing/tampering, not a
malicious predictor which ignores its input. Never accept self-written bundles
as proof without reviewing the adapter and run environment.
"""
from __future__ import annotations

import hashlib
import io
import json
import uuid
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .domains import validate_d1_view


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def run_d1(category_dir, out, model, config, predict, *, synchronize=None, telemetry=None):
    """Read verified bytes once, decode those bytes, pass the image to predict.

    predict(image) returns (score, map); outputs and configuration are sealed
    with the input sidecar and a unique run ID. Failed runs remain in place.
    """
    category_dir, out = Path(category_dir), Path(out)
    sidecar = validate_d1_view(category_dir)
    if model not in ('m0_patchcore', 'm1_efficientad', 'm2_anomalydino'):
        raise ValueError('unknown model')
    if not isinstance(config, dict) or not config:
        raise ValueError('model config must be nonempty')
    config_hash = sha(canonical(config))
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(category_dir.resolve()):
        raise FileExistsError('output must be new and outside input')
    out.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    predictions = []
    sync = synchronize or (lambda: None)
    for index, image_id in enumerate(sidecar['val_images']):
        end_to_end_start = time.perf_counter()
        data = (category_dir / image_id).read_bytes()
        input_hash = sha(data)
        if input_hash != sidecar['files'][image_id]['derived_sha256']:
            raise ValueError('D1 input digest mismatch')
        with Image.open(io.BytesIO(data)) as im:
            image = im.convert('RGB')
        sync(); start = time.perf_counter()
        prediction = predict(image)
        sync()
        elapsed = time.perf_counter() - start
        if model == 'm0_patchcore' and not isinstance(prediction, dict):
            raise ValueError('PatchCore requires complete score stages')
        stage_files = {}
        if isinstance(prediction, dict):
            score, anomaly = prediction['image_score'], prediction['smoothed']
            patch_scores = np.asarray(prediction['patch_scores'])
            if patch_scores.ndim != 2 or not np.isfinite(patch_scores).all():
                raise ValueError('invalid patch scores')
            distances = np.asarray(prediction['neighbor_distances'])
            indices = np.asarray(prediction['neighbor_indices'])
            upsampled = np.asarray(prediction['upsampled'])
            if (distances.ndim != 3 or distances.shape[:2] != patch_scores.shape or
                indices.shape != distances.shape or not np.issubdtype(indices.dtype, np.integer) or
                (indices < 0).any() or not np.isfinite(distances).all() or
                upsampled.shape != (224, 224) or not np.isfinite(upsampled).all() or
                not np.allclose(patch_scores, distances.mean(axis=2)) or
                not np.isfinite(score) or not np.isclose(score, patch_scores.max())):
                raise ValueError('invalid or inconsistent PatchCore score stages')
            for name in ('neighbor_distances', 'neighbor_indices', 'patch_scores', 'upsampled'):
                stage_path = out / f'{name}-{index:06d}.npy'
                with stage_path.open('xb') as f:
                    np.save(f, np.asarray(prediction[name]), allow_pickle=False)
                stage_files[name] = {'path': stage_path.name, 'sha256': sha(stage_path.read_bytes())}
        elif model in ('m1_efficientad', 'm2_anomalydino') and isinstance(prediction, tuple) and len(prediction) == 3:
            score, anomaly, model_seconds = prediction
            if not np.isfinite(model_seconds) or model_seconds <= 0:
                raise ValueError('invalid model timing')
        else:
            score, anomaly = prediction
        path = out / f'map-{index:06d}.npy'
        with path.open('xb') as f:
            np.save(f, np.asarray(anomaly), allow_pickle=False)
        predictions.append({'id': image_id, 'domain': 'd1', 'geometry': 'd1_input_frame',
                            'input_sha256': input_hash, 'run_id': run_id,
                            'map': path.name, 'map_sha256': sha(path.read_bytes()),
                            'score': float(score), 'inference_seconds': elapsed})
        if isinstance(prediction, dict):
            predictions[-1].update(stage_files=stage_files, patch_scores=stage_files['patch_scores']['path'],
                                   patch_sha256=stage_files['patch_scores']['sha256'])
            model_seconds = float(prediction['model_seconds'])
            if not np.isfinite(model_seconds) or model_seconds < 0: raise ValueError('invalid model timing')
            predictions[-1]['model_seconds'] = model_seconds
        elif model in ('m1_efficientad', 'm2_anomalydino') and isinstance(prediction, tuple) and len(prediction) == 3:
            predictions[-1]['model_seconds'] = float(model_seconds)
        predictions[-1]['end_to_end_seconds'] = time.perf_counter() - end_to_end_start
    pred_bytes = canonical(predictions)
    (out / 'predictions.json').write_bytes(pred_bytes)
    run = {'schema': 'd1-run-v1', 'run_id': run_id, 'domain': 'd1', 'model': model,
           'category': sidecar['category'], 'd1_sidecar_sha256': sha((category_dir / 'd1_view.json').read_bytes()),
           'config': config, 'config_sha256': config_hash, 'predictions_sha256': sha(pred_bytes),
           'input_loader': 'adrepro.d1_inference.run_d1',
           'trust_boundary': 'trusted adapter; hashes do not attest model execution'}
    if telemetry is not None:
        run['runtime'] = telemetry()
    (out / 'run.json').write_bytes(canonical(run))
    return out / 'predictions.json'


def verify_d1_run(category_dir, prediction_file, sidecar):
    category_dir, prediction_file = Path(category_dir), Path(prediction_file)
    run_path = prediction_file.parent / 'run.json'
    if prediction_file.name != 'predictions.json' or run_path.is_symlink() or not run_path.is_file():
        raise ValueError('missing D1 run provenance')
    run = json.loads(run_path.read_bytes())
    if (run.get('schema') != 'd1-run-v1' or run.get('domain') != 'd1'
        or run.get('input_loader') != 'adrepro.d1_inference.run_d1'
        or run.get('category') != sidecar['category']
        or run.get('model') not in ('m0_patchcore', 'm1_efficientad', 'm2_anomalydino')
        or not isinstance(run.get('config'), dict) or not run['config']
        or run.get('config_sha256') != sha(canonical(run['config']))
        or run.get('d1_sidecar_sha256') != sha((category_dir / 'd1_view.json').read_bytes())
        or run.get('predictions_sha256') != sha(prediction_file.read_bytes())
        or not isinstance(run.get('run_id'), str) or len(run['run_id']) != 32):
        raise ValueError('D1 run provenance mismatch')
    if run['model'] == 'm0_patchcore':
        config = run['config']
        ident = config.get('run_identity')
        fewshot = (isinstance(ident, dict) and ident.get('experiment') == 'fewshot'
                   and ident.get('shot') in (1, 4) and ident.get('reference_seed') in (0, 1, 2)
                   and len(ident.get('references', [])) == ident.get('shot'))
        fullshot = (isinstance(ident, dict) and ident.get('experiment') == 'fullshot'
                    and ident.get('shot') == -1 and ident.get('reference_seed') is None
                    and bool(ident.get('references')))
        if (not isinstance(ident, dict) or ident.get('category') != sidecar['category']
            or ident.get('domain') != 'd1' or not (fewshot or fullshot)
            or ident.get('coreset_seed') != 0
            or ident.get('protocol_version') != sidecar.get('protocol_version')
            or ident.get('d1_sidecar_sha256') != run['d1_sidecar_sha256']
            or ident.get('frozen_manifest_sha256') != sidecar.get('manifest_sha256')
            or ident.get('weights_sha256') != config.get('weights_sha256')
            or ident.get('model_config') != config.get('model')
            or ident.get('model_config', {}).get('faiss') not in ('cpu_IndexFlatL2', 'gpu_GpuIndexFlatL2')
            or not ident.get('model_config', {}).get('faiss_version')
            or ident.get('model_config', {}).get('faiss_workers') != 1
            or ident.get('model_config', {}).get('k') not in (1, 3)
            or not isinstance(ident.get('code_commit'), str) or len(ident['code_commit']) != 40):
            raise ValueError('incomplete PatchCore run identity')
        for key in ('weights_sha256', 'bank_sha256', 'reference_manifest_sha256'):
            if not isinstance(ident.get(key), str) or len(ident[key]) != 64 or any(c not in '0123456789abcdef' for c in ident[key]):
                raise ValueError('incomplete PatchCore run identity')
        if ident['model_config']['faiss'] == 'gpu_GpuIndexFlatL2':
            runtime = run.get('runtime', {})
            if (runtime.get('backend') != 'gpu' or not runtime.get('gpu_name') or not runtime.get('cuda_version')
                or not isinstance(runtime.get('torch_peak_allocated_bytes'), int)
                or not isinstance(runtime.get('torch_peak_reserved_bytes'), int)):
                raise ValueError('missing GPU runtime evidence')
        from .portable_bank import load_compatible_bank
        group_root = prediction_file.parent.parent
        _, bank_meta, _ = load_compatible_bank(group_root / 'bank', ident)
        if bank_meta['bank_file_sha256'] != ident['bank_sha256']:
            raise ValueError('PatchCore bank identity mismatch')
        refs_path = group_root / 'references.json'
        if refs_path.is_symlink() or not refs_path.is_file() or sha(refs_path.read_bytes()) != ident['reference_manifest_sha256']:
            raise ValueError('PatchCore reference manifest mismatch')
        refs = json.loads(refs_path.read_bytes())
        if (refs.get('category') != ident['category'] or refs.get('shot') != ident['shot']
            or refs.get('reference_seed') != ident['reference_seed']
            or refs.get('manifest_sha256') != ident['frozen_manifest_sha256']
            or len(refs.get('references', [])) != len(ident['references'])):
            raise ValueError('PatchCore reference identity mismatch')
        for order, (ref, recorded) in enumerate(zip(refs['references'], ident['references'])):
            rel = recorded.get('path', '')
            item = sidecar['files'].get(rel, {})
            if (ref.get('order') != order or ref.get('path') != f"{ident['category']}/{rel}"
                or ref.get('sha256') != recorded.get('source_sha256')
                or item.get('source_sha256') != ref.get('sha256')
                or item.get('derived_sha256') != recorded.get('d1_sha256')):
                raise ValueError('PatchCore reference identity mismatch')
    if run['model'] == 'm1_efficientad':
        config = run['config']
        # Synthetic fixtures can exercise evaluation, but are explicitly barred
        # from comparison. All other EfficientAD runs require the actual job.
        if not (config.get('model_variant') == 'synthetic_test' and config.get('fixture') is True):
            from .efficientad_inference import inspect_job, inference_source_hashes
            job = config.get('job')
            if (config.get('adapter') != 'adrepro.efficientad_inference.run_predictions'
                or not isinstance(job, dict) or not isinstance(job.get('job_dir'), str)
                or inspect_job(job['job_dir'], category_dir) != job
                or config.get('source_sha256') != inference_source_hashes()
                or not isinstance(config.get('code_commit'), str) or len(config['code_commit']) != 40):
                raise ValueError('EfficientAD training job identity mismatch')
            purpose = job['job_identity']['purpose']
            expected_variant = 'efficientad_s' if purpose == 'formal' else 'synthetic_test'
            if config.get('model_variant') != expected_variant:
                raise ValueError('EfficientAD experiment purpose mismatch')
            model_path = prediction_file.parent / 'model_weights.pt'
            if (config.get('model_file') != 'model_weights.pt' or model_path.is_symlink() or not model_path.is_file()
                or model_path.stat().st_size != config.get('model_bytes')
                or sha(model_path.read_bytes()) != config.get('model_sha256')):
                raise ValueError('EfficientAD model artifact identity mismatch')
            runtime = run.get('runtime', {})
            if config.get('backend') not in ('cpu', 'gpu') or runtime.get('backend') != config['backend']:
                raise ValueError('EfficientAD backend identity mismatch')
            if config['backend'] == 'gpu' and (not runtime.get('gpu_name') or not runtime.get('cuda_version')
                    or not isinstance(runtime.get('torch_peak_allocated_bytes'), int)
                    or not isinstance(runtime.get('torch_peak_reserved_bytes'), int)):
                raise ValueError('missing EfficientAD GPU runtime evidence')
    if run['model'] == 'm2_anomalydino':
        from .m0_bank import load_bank
        config = run['config']; ident = config.get('run_identity')
        if not isinstance(ident, dict):
            raise ValueError('incomplete AnomalyDINO D1 identity')
        shot = ident.get('shot')
        seed_ok = (ident.get('reference_seed') in (0, 1, 2) if shot in (1, 4)
                   else ident.get('reference_seed') is None if shot == -1 else False)
        if (ident.get('domain') != 'd1' or ident.get('category') != sidecar['category']
            or shot not in (-1, 1, 4) or not seed_ok
            or ident.get('d1_sidecar_sha256') != run['d1_sidecar_sha256']
            or ident.get('frozen_manifest_sha256') != sidecar.get('manifest_sha256')
            or config.get('weights_sha256') != ident.get('weights_sha256')
            or config.get('model_variant') != ident.get('model_name')
            or config.get('upstream_commit') != 'b9d1c2648e3a5247437d4d953d907a8f3d994457'
            or config.get('faiss') not in ('cpu_IndexFlatL2', 'gpu_GpuIndexFlatL2')
            or config.get('backend') not in ('cpu', 'gpu') or config.get('k') != 1):
            raise ValueError('incomplete AnomalyDINO D1 identity')
        if config.get('backend') == 'gpu':
            runtime = run.get('runtime', {})
            if (runtime.get('backend') != 'gpu' or not runtime.get('gpu_name') or not runtime.get('cuda_version')
                or not isinstance(runtime.get('torch_peak_allocated_bytes'), int)
                or not isinstance(runtime.get('torch_peak_reserved_bytes'), int)):
                raise ValueError('missing AnomalyDINO GPU runtime evidence')
        group_root = prediction_file.parent.parent
        _, bank_meta = load_bank(group_root / 'bank', ident)
        if bank_meta.get('bank_file_sha256') != config.get('bank_sha256'):
            raise ValueError('AnomalyDINO bank identity mismatch')
        ref_path = group_root / 'references.json'
        if ref_path.is_symlink() or not ref_path.is_file() or sha(ref_path.read_bytes()) != ident.get('reference_manifest_sha256'):
            raise ValueError('AnomalyDINO reference manifest mismatch')
    records = json.loads(prediction_file.read_bytes())
    for record in records:
        image_id = record['id']
        if (run['model'] == 'm1_efficientad'
            and not (run['config'].get('fixture') is True and run['config'].get('model_variant') == 'synthetic_test')
            and (isinstance(record.get('model_seconds'), bool)
                 or not isinstance(record.get('model_seconds'), (int, float))
                 or not np.isfinite(record['model_seconds']) or record['model_seconds'] <= 0)):
            raise ValueError('missing EfficientAD model timing')
        if (record.get('run_id') != run['run_id'] or record.get('domain') != 'd1'
            or record.get('geometry') != 'd1_input_frame'
            or image_id not in sidecar['val_images']
            or record.get('input_sha256') != sidecar['files'][image_id]['derived_sha256']
            or record.get('input_sha256') != sha((category_dir / image_id).read_bytes())):
            raise ValueError('D1 input or run identity mismatch')
        p = prediction_file.parent / record['map']
        if p.is_symlink() or not p.resolve().is_relative_to(prediction_file.parent.resolve()) or not p.is_file():
            raise ValueError('invalid map path')
        if record.get('map_sha256') != sha(p.read_bytes()):
            raise ValueError('D1 map digest mismatch')
        stages = record.get('stage_files', {})
        if run['model'] == 'm0_patchcore' and set(stages) != {'neighbor_distances', 'neighbor_indices', 'patch_scores', 'upsampled'}:
            raise ValueError('missing PatchCore score stages')
        for stage in stages.values():
            member = prediction_file.parent / stage['path']
            if member.is_symlink() or not member.is_file() or not member.resolve().is_relative_to(prediction_file.parent.resolve()) or sha(member.read_bytes()) != stage['sha256']:
                raise ValueError('D1 patch digest mismatch or corrupt score stage')
        if 'patch_scores' in record:
            patch = prediction_file.parent / record['patch_scores']
            if patch.is_symlink() or not patch.is_file() or not patch.resolve().is_relative_to(prediction_file.parent.resolve()) or sha(patch.read_bytes()) != record.get('patch_sha256'):
                raise ValueError('D1 patch digest mismatch')
    return run
