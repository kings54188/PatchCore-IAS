#!/usr/bin/env python3
"""Stage A: one verified reference, official PatchCore, local WRN50 weights only."""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from first_gpu_data import digest
from stage_a_data import MANIFEST, MANIFEST_SHA256, FROZEN_MANIFEST_SHA256, verify

PINNED = 'fcaa92f124fb1ad74a7acf56726decd4b27cbcad'
VENDOR_MANIFEST_SHA256 = '15219d240d90b49933c06952a070bae4c64fb16d5c53a7efb816a4628220e3e0'


def verify_vendor(official, manifest_path):
    official = Path(official)
    if (official / '.git').exists():
        commit = subprocess.check_output(['git', '-C', str(official), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(official), 'status', '--porcelain'], text=True).strip()
        diff = subprocess.check_output(['git', '-C', str(official), 'diff', '--', 'bin/run_patchcore.py'])
        if commit != PINNED or dirty != 'M bin/run_patchcore.py' or diff != (ROOT / 'patches/patchcore-cli-knn.patch').read_bytes():
            raise ValueError('official checkout differs from pinned commit and approved patch')
        return commit
    manifest_path = Path(manifest_path)
    if digest(manifest_path) != VENDOR_MANIFEST_SHA256:
        raise ValueError('portable vendor manifest SHA256 mismatch')
    manifest = json.loads(manifest_path.read_text())
    if manifest['upstream_commit'] != PINNED:
        raise ValueError('portable vendor commit mismatch')
    expected = manifest['files']
    actual = set()
    for p in official.rglob('*'):
        if p.is_symlink(): raise ValueError('portable vendor symlink forbidden')
        if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
            actual.add(p.relative_to(official).as_posix())
    if actual != set(expected): raise ValueError('portable vendor file set mismatch')
    for rel, sha in expected.items():
        if digest(official / rel) != sha: raise ValueError('portable vendor file hash mismatch')
    return PINNED


def checked_file(path, sha):
    path = Path(path).resolve()
    if len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha):
        raise ValueError('explicit lowercase SHA256 required')
    if digest(path) != sha:
        raise ValueError('weight SHA256 mismatch')
    return path


def validate_result(scores, maps):
    import numpy as np
    s, m = np.asarray(scores), np.asarray(maps)
    if s.size != 1 or m.shape != (1, 224, 224) or not np.isfinite(s).all() or not np.isfinite(m).all():
        raise ValueError(f'invalid output shape or numerical values: {s.shape}, {m.shape}')
    return list(s.shape), list(m.shape)


def verify_export(path, image_id):
    import numpy as np
    required = {'metadata.json', 'prediction.json', 'neighbor_distances.npy', 'neighbor_indices.npy',
                'patch_scores.npy', 'upsampled.npy', 'smoothed.npy'}
    entries = list(Path(path).iterdir())
    if {p.name for p in entries} != required or any(p.is_symlink() or not p.is_file() for p in entries):
        raise ValueError('export file set mismatch')
    metadata = json.loads((Path(path) / 'metadata.json').read_text())
    if metadata.get('id') != image_id:
        raise ValueError('export image ID mismatch')
    for p in entries:
        if p.suffix == '.npy' and not np.isfinite(np.load(p, allow_pickle=False)).all():
            raise ValueError('export contains non-finite values')
    return {p.name: digest(p) for p in sorted(entries)}


def load_inputs(view, rows, dataset_class, dataset_split):
    train = dataset_class(str(Path(view).resolve()), 'metal_nut', resize=256, imagesize=224, split=dataset_split.TRAIN)
    test = dataset_class(str(Path(view).resolve()), 'metal_nut', resize=256, imagesize=224, split=dataset_split.TEST)
    if len(train) != 1 or len(test) != 1:
        raise ValueError('expected one reference and one independent normal input')
    reference, normal = train[0], test[0]
    if not reference['image_path'].endswith(rows[0]['image']) or not normal['image_path'].endswith(rows[1]['image']):
        raise ValueError('reference or independent input path mismatch')
    return reference, normal


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--view', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--weights-sha256', required=True)
    p.add_argument('--weight-source', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    if not args.weight_source.strip():
        raise ValueError('weight source required')
    if digest(MANIFEST) != MANIFEST_SHA256:
        raise ValueError('frozen manifest hash mismatch')
    rows = verify(args.view, MANIFEST)
    weight = checked_file(args.weights, args.weights_sha256)
    official = ROOT / 'third_party/patchcore-inspection'
    commit = verify_vendor(official, ROOT / 'configs/stage_a_vendor_manifest.json')
    out = Path(args.out).resolve()
    if out.exists():
        raise ValueError('output already exists')
    import numpy as np
    import torch
    import torchvision
    import faiss
    if not torch.cuda.is_available() or not hasattr(faiss, 'StandardGpuResources'):
        raise RuntimeError('CUDA and GPU FAISS required')
    sys.path.insert(0, str(official / 'src'))
    from patchcore.common import FaissNN
    from patchcore.patchcore import PatchCore
    from patchcore.sampler import ApproximateGreedyCoresetSampler
    from patchcore.datasets.mvtec import MVTecDataset, DatasetSplit
    torch.manual_seed(0); np.random.seed(0); torch.cuda.manual_seed_all(0)
    device = torch.device('cuda:0')
    reference, normal = load_inputs(args.view, rows, MVTecDataset, DatasetSplit)
    image = reference['image'].unsqueeze(0)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    backbone = torchvision.models.wide_resnet50_2(weights=None)
    state = torch.load(weight, map_location='cpu', weights_only=True)
    backbone.load_state_dict(state, strict=True)
    model = PatchCore(device)
    model.load(backbone=backbone, layers_to_extract_from=['layer2', 'layer3'], device=device,
               input_shape=(3, 224, 224), pretrain_embed_dimension=1024, target_embed_dimension=1024,
               patchsize=3, anomaly_score_num_nn=1,
               featuresampler=ApproximateGreedyCoresetSampler(0.1, device), nn_method=FaissNN(True, 4))
    torch.cuda.synchronize(device); loaded = time.perf_counter()
    model.fit([image]); torch.cuda.synchronize(device); built = time.perf_counter()
    build_peak_allocated = torch.cuda.max_memory_allocated(device)
    build_peak_reserved = torch.cuda.max_memory_reserved(device)
    from adrepro.patchcore_export import predict_stages, write_export
    from PIL import Image
    bank_size = int(model.anomaly_scorer.detection_features.shape[0])
    if bank_size != 78:
        raise ValueError(f'expected 78 coreset vectors for 784 patches at 10%, got {bank_size}')
    results = []
    for kind, item, row in (('reference', reference, rows[0]), ('independent_normal', normal, rows[1])):
        tensor = item['image'].unsqueeze(0)
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device); inference_start = time.perf_counter()
        stages = predict_stages(model, tensor)
        torch.cuda.synchronize(device); inference_end = time.perf_counter()
        score_shape, map_shape = validate_result([stages['image_score']], [stages['smoothed']])
        if stages['patch_scores'].shape != (28, 28):
            raise ValueError('unexpected patch grid; expected 28x28')
        with Image.open(item['image_path']) as original:
            original_wh = original.size
        provenance = {'reference_id': rows[0]['image'], 'reference_sha256': rows[0]['image_sha256'],
                      'weights_sha256': args.weights_sha256, 'image_sha256': row['image_sha256'],
                      'upstream_commit': commit, 'memory_bank_size': bank_size,
                      'model_config': {'backbone': 'wide_resnet50_2', 'layers': ['layer2', 'layer3'], 'k': 1,
                                       'resize': 256, 'crop': 224, 'patchsize': 3, 'coreset': 0.1, 'seed': 0}}
        export_dir = out / f'{kind}_export'
        write_export(export_dir, row['image'], original_wh, stages, provenance, rows)
        files = verify_export(export_dir, row['image'])
        results.append({'kind': kind, 'input_id': row['image'], 'input_sha256': row['image_sha256'],
                        'reference_id': rows[0]['image'], 'score_shape': score_shape, 'map_shape': map_shape,
                        'numerical_finite': True, 'inference_seconds': inference_end - inference_start,
                        'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                        'torch_peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
                        'export_files_sha256': files})
    report = {'stage': 'A', 'status': 'passed', 'model': 'official_patchcore', 'category': 'metal_nut',
              'shot': 1, 'seed': 0, 'reference': rows[0]['image'], 'reference_sha256': rows[0]['image_sha256'],
              'frozen_manifest_sha256': FROZEN_MANIFEST_SHA256, 'stage_a_manifest_sha256': MANIFEST_SHA256, 'weight': str(weight), 'weight_sha256': args.weights_sha256,
              'weight_source': args.weight_source, 'patchcore_commit': commit, 'torch': torch.__version__,
              'torchvision': torchvision.__version__, 'cuda': torch.version.cuda, 'faiss': getattr(faiss, '__version__', 'unknown'),
              'gpu': torch.cuda.get_device_name(device), 'memory_bank_size': bank_size,
              'load_seconds': loaded-start, 'build_seconds': built-loaded,
              'load_and_build_peak_allocated_bytes': build_peak_allocated,
              'load_and_build_peak_reserved_bytes': build_peak_reserved, 'inputs': results,
              'memory_note': 'PyTorch allocator peak; FAISS and other CUDA allocations may be excluded'}
    (out / 'stage_a.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))

if __name__ == '__main__':
    main()
