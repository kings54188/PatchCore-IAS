"""CPU orchestration for a single verified PatchCore few-shot group.

The caller constructs the pinned PatchCore model; this module consumes only
reference rows in the prevalidated identity. Incomplete unregistered files
are never adopted automatically after an interruption.
"""
from __future__ import annotations
import json
import csv
import hashlib
import io
import statistics
import time
from pathlib import Path, PurePosixPath
import numpy as np
import torch
from PIL import Image

from .domains import validate_d1_view
from .fewshot_state import RunState
from .fewshot_plan import digest
from .m0_bank import fit_official_bank, load_bank, save_bank
from .patchcore_d1 import PREPROCESS, d1_tensor, load_verified_weights, run_patchcore_d1
from .domain_eval import evaluate_d1
from .patchcore_backend import validate_backend
from .portable_bank import bank_identity_for


def run_group(root, identity, reference_file, d1_category, source_category, weights, model, manifest, *, resume=False, confirm_resume=False, hook=None, gpu_authorized=False, reuse_bank=None):
    """Execute one isolated group; a resume always requires explicit confirmation."""
    root, d1_category, source_category, reference_file = Path(root), Path(d1_category), Path(source_category), Path(reference_file)
    for source in (d1_category, source_category):
        if root.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(root.resolve()):
            raise ValueError('output must be separate from inputs')
    for source_file in (reference_file, Path(weights), Path(manifest)):
        if source_file.resolve().is_relative_to(root.resolve()):
            raise ValueError('output must be separate from inputs')
    if resume and not confirm_resume:
        raise ValueError('resume requires explicit human confirmation')
    import faiss
    expected_mode = identity.get('model_config', {}).get('faiss')
    backend = 'gpu' if expected_mode == 'gpu_GpuIndexFlatL2' else 'cpu'
    selected = validate_backend(backend, gpu_authorized, torch, faiss)
    if torch.device(model.device).type != torch.device(selected['device']).type or expected_mode != selected['faiss']:
        raise ValueError('requested model and FAISS backend mismatch')
    from patchcore.common import FaissNN
    from patchcore.patchcore import PatchCore
    from patchcore.sampler import ApproximateGreedyCoresetSampler
    config = identity.get('model_config', {})
    if (not isinstance(model, PatchCore) or not isinstance(model.anomaly_scorer.nn_method, FaissNN)
        or model.anomaly_scorer.nn_method.on_gpu != (backend == 'gpu') or model.anomaly_scorer.n_nearest_neighbours != 1 or config.get('k') != 1
        or not isinstance(model.featuresampler, ApproximateGreedyCoresetSampler) or model.featuresampler.percentage != 0.1
        or config.get('coreset') != 0.1 or list(model.layers_to_extract_from) != config.get('layers')
        or list(model.input_shape) != config.get('input_shape') or model.patch_maker.patchsize != config.get('patchsize')
        or model.patch_maker.stride != 1 or model.target_embed_dimension != config.get('embedding_dimension')
        or torch.device(model.featuresampler.device).type != torch.device(selected['device']).type):
        raise ValueError('PatchCore FAISS/device configuration mismatch')
    def synchronize():
        if backend == 'gpu': torch.cuda.synchronize(model.device)
    def telemetry():
        result = {'backend': backend, 'faiss_version': faiss.__version__, 'torch_version': torch.__version__}
        if backend == 'gpu':
            result.update(gpu_name=torch.cuda.get_device_name(model.device), cuda_version=torch.version.cuda,
                          torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(model.device),
                          torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(model.device),
                          gpu_memory_scope='PyTorch allocator only; excludes FAISS and other allocations')
        return result
    if identity.get('domain') != 'd1' or identity.get('experiment') != 'fewshot' or identity.get('coreset_seed') != 0:
        raise ValueError('invalid few-shot identity')
    if reference_file.is_symlink() or not reference_file.is_file():
        raise ValueError('reference manifest missing or symlinked')
    reference_bytes = reference_file.read_bytes()
    if hashlib.sha256(reference_bytes).hexdigest() != identity.get('reference_manifest_sha256'):
        raise ValueError('reference manifest changed')
    side = validate_d1_view(d1_category)
    if (digest(d1_category / 'd1_view.json') != identity.get('d1_sidecar_sha256') or side['category'] != identity['category']
        or side.get('manifest_sha256') != identity.get('frozen_manifest_sha256')):
        raise ValueError('D1 identity mismatch')
    reference = json.loads(reference_bytes)
    if (reference.get('schema') != 'shared-fewshot-references-v1' or reference.get('category') != identity['category']
        or reference.get('shot') != identity['shot'] or reference.get('reference_seed') != identity['reference_seed']
        or reference.get('manifest_sha256') != identity.get('frozen_manifest_sha256')):
        raise ValueError('reference manifest identity mismatch')
    manifest_bytes = Path(manifest).read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != identity.get('frozen_manifest_sha256'):
        raise ValueError('frozen manifest digest mismatch')
    rows = [r for r in csv.DictReader(io.StringIO(manifest_bytes.decode('utf-8-sig'), newline=''))
            if r['category'] == identity['category']]
    val = [r for r in rows if r['split'] == 'val']
    if len({r['image'] for r in val}) != len(val) or {r['image'] for r in val} != set(side['val_images']):
        raise ValueError('frozen validation IDs mismatch')
    for row in val:
        if (row['label'] not in ('0', '1') or side['files'][row['image']]['source_sha256'] != row['image_sha256']
            or (row['mask'] and side['files'][row['mask']]['source_sha256'] != row['mask_sha256'])):
            raise ValueError('frozen validation identity mismatch')
    entries = reference.get('references', [])
    if len(entries) != identity['shot'] or len(identity['references']) != identity['shot']:
        raise ValueError('wrong reference count')
    for i, (original, recorded) in enumerate(zip(entries, identity['references'])):
        rel = recorded['path']; item = side['files'].get(rel, {})
        parts = PurePosixPath(rel)
        if (parts.is_absolute() or '..' in parts.parts or len(parts.parts) != 3 or parts.parts[:2] != ('train', 'good')
            or original['order'] != i or original['path'] != f"{identity['category']}/{rel}"
            or original['sha256'] != recorded['source_sha256'] or item.get('source_sha256') != original['sha256']
            or item.get('derived_sha256') != recorded['d1_sha256'] or digest(d1_category / rel) != recorded['d1_sha256']):
            raise ValueError('reference identity mismatch')
        original_file = source_category / rel
        if (original_file.is_symlink() or not original_file.is_file()
            or not original_file.resolve().is_relative_to(source_category.resolve())
            or digest(original_file) != recorded['source_sha256']):
            raise ValueError('reference source file digest mismatch')
    if len({r['path'] for r in identity['references']}) != identity['shot']:
        raise ValueError('duplicate references')
    if digest(weights) != identity['weights_sha256']:
        raise ValueError('weights identity mismatch')
    portable_identity = bank_identity_for(identity)
    reusable = None
    if reuse_bank is not None:
        source_bank = Path(reuse_bank)
        if source_bank.resolve().is_relative_to(root.resolve()) or root.resolve().is_relative_to(source_bank.resolve()):
            raise ValueError('reused bank must be outside destination run')
        reusable = load_bank(source_bank, portable_identity)
        stats = reusable[1]['statistics']
        if stats.get('train_images') != identity['shot'] or not isinstance(stats.get('bank_build_seconds'), (int, float)):
            raise ValueError('reused bank lacks validated reference count or build timing')
    state = RunState(root, identity, resume=resume)
    callback = hook or (lambda stage: None)
    try:
        state.start()
        if backend == 'gpu': torch.cuda.reset_peak_memory_stats(model.device)
        load_verified_weights(model.backbone, weights, identity['weights_sha256'])
        if 'references.json' not in state.state['files']:
            with (root / 'references.json').open('xb') as f: f.write(reference_bytes)
            state.register('references.json')
        if 'bank/bank.npy' not in state.state['files']:
            if reusable is None:
                torch.manual_seed(0); np.random.seed(0)
                observed_references = []
                def training_images():
                    for ref in identity['references']:
                        path = d1_category / ref['path']
                        image_bytes = path.read_bytes()
                        if hashlib.sha256(image_bytes).hexdigest() != ref['d1_sha256']:
                            raise ValueError('reference changed while building bank')
                        observed_references.append(ref['path'])
                        with Image.open(io.BytesIO(image_bytes)) as im:
                            yield d1_tensor(im.convert('RGB'), PREPROCESS)
                synchronize(); build_start = time.perf_counter()
                bank, count = fit_official_bank(model, training_images())
                synchronize()
                build_seconds = time.perf_counter() - build_start
                if observed_references != [r['path'] for r in identity['references']]:
                    raise ValueError('bank reference order or count mismatch')
                statistics_data = {'train_images': len(entries), 'candidate_patches': count, 'bank_build_seconds': build_seconds, 'reused': False}
            else:
                bank, previous = reusable
                statistics_data = dict(previous['statistics'], reused=True, reused_from_bank_sha256=previous['bank_file_sha256'])
            new_meta = save_bank(root / 'bank', bank, portable_identity, statistics_data)
            if reusable is not None and new_meta['bank_file_sha256'] != reusable[1]['bank_file_sha256']:
                raise ValueError('copied bank hash changed')
            state.register_many(['bank/bank.npy', 'bank/bank.json'])
        callback('bank_registered')
        bank, bank_meta = load_bank(root / 'bank', portable_identity)
        if reusable is not None and bank_meta['bank_file_sha256'] != reusable[1]['bank_file_sha256']:
            raise ValueError('reused bank does not match registered bank')
        model.anomaly_scorer.fit([bank])
        if 'inference/predictions.json' not in state.state['files']:
            result_identity = dict(identity, bank_sha256=bank_meta['bank_file_sha256'])
            run_patchcore_d1(d1_category, root / 'inference', model, identity['model_config'], weights,
                             identity['weights_sha256'], bank_dir=root / 'bank', bank_identity=portable_identity,
                             run_identity=result_identity, synchronize=synchronize, telemetry=telemetry)
            output_files = [p.relative_to(root).as_posix() for p in (root / 'inference').rglob('*') if p.is_file()]
            state.register_many(output_files)
        callback('inference_registered')
        if 'metrics.json' not in state.state['files']:
            runtime = [dict(r, id=r['image'], label=int(r['label'])) for r in rows if r['split'] == 'val']
            result = evaluate_d1(runtime, d1_category, root / 'inference/predictions.json', category=identity['category'])
            records = json.loads((root / 'inference/predictions.json').read_bytes())
            timing = [r['inference_seconds'] for r in records]
            model_timing = [r['model_seconds'] for r in records]
            end_to_end = [r['end_to_end_seconds'] for r in records]
            result.update(inference_mean_seconds=statistics.mean(timing), inference_p50_seconds=float(np.percentile(timing, 50)),
                          inference_p95_seconds=float(np.percentile(timing, 95)), bank_vectors=len(bank),
                          model_mean_seconds=statistics.mean(model_timing),
                          model_p50_seconds=float(np.percentile(model_timing, 50)),
                          model_p95_seconds=float(np.percentile(model_timing, 95)),
                          end_to_end_mean_seconds=statistics.mean(end_to_end),
                          end_to_end_p50_seconds=float(np.percentile(end_to_end, 50)),
                          end_to_end_p95_seconds=float(np.percentile(end_to_end, 95)),
                          bank_bytes=(root / 'bank/bank.npy').stat().st_size, weights_bytes=Path(weights).stat().st_size,
                          stored_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
                          bank_build_seconds=bank_meta['statistics']['bank_build_seconds'],
                          bank_reused=bank_meta['statistics'].get('reused', False),
                          bank_build_scope=('original build time copied from source bank metadata; no rebuild in this run'
                                            if bank_meta['statistics'].get('reused') else
                                            'reference tensorization, feature extraction and coreset; excludes model loading and bank export'),
                          timing_scope='D1 tensorization, feature extraction, nearest-neighbour scoring and maps; excludes image decoding and export',
                          model_timing_scope='synchronized host-to-device transfer, feature extraction, FAISS and map generation; excludes D1 tensorization, decoding and export',
                          end_to_end_timing_scope='D1 file read, hash, decode, model, output arrays and associated hashes',
                          runtime=json.loads((root / 'inference/run.json').read_bytes()).get('runtime', {}),
                          storage_scope='run files before metrics.json')
            report = {'status': 'complete', 'identity': dict(identity, bank_sha256=bank_meta['bank_file_sha256']), 'metrics': result}
            with (root / 'metrics.json').open('x') as f:
                json.dump(report, f, sort_keys=True, indent=2, allow_nan=False); f.write('\n')
            state.register('metrics.json')
        callback('metrics_registered')
        state.finish('complete')
        return root / 'metrics.json'
    except BaseException:
        try:
            state.finish('failed')
        except Exception:
            pass  # unregistered remnants remain in place for manual review
        raise
    finally:
        state.close()
