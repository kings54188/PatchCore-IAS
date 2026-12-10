"""Read-only CPU inference using delivered M0' (center224) and Bc(4)' (four-window) banks.

Supports both standard center-crop (224x224, M0' 80%-subset bank) and four-window
overlapping inference with Agg-2 (K=256) scoring on a fused 256x256 canvas
(Bc(4)' four-window pooled bank), plus optional ONNX Runtime CPU acceleration
for the frozen Legacy-BN backbone.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = ('metal_nut', 'screw', 'cable', 'transistor', 'grid')
WEIGHT_SHA = '95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8'
MANIFEST_SHA = '9872f05c1080da92fa8247bbe42de4ccb7fc701d510a42fecce49d6f8bd2f954'
UPSTREAM = 'fcaa92f124fb1ad74a7acf56726decd4b27cbcad'
CONFIG = {'backbone': 'wide_resnet50_2', 'weights': 'IMAGENET1K_V1',
          'layers': ['layer2', 'layer3'], 'resize': 256, 'crop': 224,
          'patchsize': 3, 'k': 1, 'coreset': 0.1,
          'sampler': 'approx_greedy_coreset', 'embedding_dimension': 1024,
          'seed': 0, 'faiss': 'GPU', 'augmentation': False}

ONNX_MODEL_PATH = ROOT / 'system/models/wide_resnet50_2_legacy_bn_l2l3.onnx'
TILES_C = ((0, 0), (32, 0), (0, 32), (32, 32))
AGG2_TOP_K = 256
PROTOCOL_CENTER = 'center224'
PROTOCOL_FOUR_WINDOW = 'four_window_agg2'
PROTOCOLS = (PROTOCOL_CENTER, PROTOCOL_FOUR_WINDOW)
BC4_BANK_TYPE = 'bc4_four_window'
BC4_BN_MODE = 'v1_legacy_43_129_0'
BC4_TARGET_VECTORS = {
    'metal_nut': 17248,
    'screw': 25088,
    'cable': 17561,
    'transistor': 16699,
    'grid': 20697,
}
M0PRIME_BANK_TYPE = 'm0prime_center224'
M0PRIME_BN_MODE = 'v1_legacy_43_129_0'
M0PRIME_TARGET_VECTORS = BC4_TARGET_VECTORS

_ARM_C_WEIGHT_MAP = np.zeros((256, 256), dtype=np.float32)
for _tx, _ty in TILES_C:
    _ARM_C_WEIGHT_MAP[_ty:_ty + 224, _tx:_tx + 224] += 1.0

_ORT_CACHE: dict[tuple[str, int, int], object] = {}


def m0_archived_group_dir(category):
    if category not in CATEGORIES:
        raise ValueError('unsupported category')
    if category == 'metal_nut':
        return ROOT / 'artifacts/m0-metal-nut-20261109-1045/metal_nut'
    return ROOT / 'artifacts/stage-d-20261109/returned/results' / category


def group_dir(category):
    if category not in CATEGORIES:
        raise ValueError('unsupported category')
    return ROOT / 'artifacts/m0prime-centre' / category


def bc4_group_dir(category):
    if category not in CATEGORIES:
        raise ValueError('unsupported category')
    return ROOT / 'artifacts/bc4-fourwindow' / category


def protocol_group_dir(category: str, protocol: str = PROTOCOL_CENTER) -> Path:
    if protocol == PROTOCOL_CENTER:
        return group_dir(category)
    if protocol == PROTOCOL_FOUR_WINDOW:
        return bc4_group_dir(category)
    raise ValueError(f'unsupported protocol: {protocol}')


def _validate_m0prime_identity(category: str, identity: dict) -> None:
    expected_vectors = M0PRIME_TARGET_VECTORS[category]
    coreset_ratio = identity.get('coreset_ratio')
    cfg = identity.get('config')
    if (
        identity.get('bank_type') != M0PRIME_BANK_TYPE
        or identity.get('category') != category
        or identity.get('bn_mode') != M0PRIME_BN_MODE
        or identity.get('seed') != 0
        or identity.get('use_backbone_rng_offset') is not True
        or identity.get('target_vectors') != expected_vectors
        or identity.get('train_split_policy') != 'holdout_80_20_seed42'
        or identity.get('train_split_seed') != 42
        or not isinstance(coreset_ratio, (int, float))
        or abs(float(coreset_ratio) - 0.125) > 5e-4
        or identity.get('weights_sha256') != WEIGHT_SHA
        or identity.get('manifest_sha256') != MANIFEST_SHA
        or identity.get('patchcore_commit') != UPSTREAM
        or not isinstance(cfg, dict)
        or cfg.get('backbone') != 'wide_resnet50_2'
        or cfg.get('weights') != 'IMAGENET1K_V1'
        or cfg.get('layers') != ['layer2', 'layer3']
        or cfg.get('resize') != 256
        or cfg.get('crop') != 224
        or cfg.get('patchsize') != 3
        or cfg.get('k') != 1
        or cfg.get('sampler') != 'approx_greedy_coreset'
        or cfg.get('embedding_dimension') != 1024
        or cfg.get('seed') != 0
        or cfg.get('augmentation') is not False
        or cfg.get('bn_mode') != M0PRIME_BN_MODE
        or cfg.get('target_vectors') != expected_vectors
        or cfg.get('coreset_ratio') != coreset_ratio
        or cfg.get('use_backbone_rng_offset') is not True
    ):
        raise ValueError("formal M0' identity mismatch")


def _validate_bc4_identity(category: str, identity: dict) -> None:
    expected_tiles = [list(t) for t in TILES_C]
    expected_vectors = BC4_TARGET_VECTORS[category]
    coreset_ratio = identity.get('coreset_ratio')
    cfg = identity.get('config')
    if (
        identity.get('bank_type') != BC4_BANK_TYPE
        or identity.get('category') != category
        or identity.get('tiles') != expected_tiles
        or identity.get('bn_mode') != BC4_BN_MODE
        or identity.get('seed') != 0
        or identity.get('use_backbone_rng_offset') is not True
        or identity.get('target_vectors') != expected_vectors
        or not isinstance(coreset_ratio, (int, float))
        or (abs(float(coreset_ratio) - 0.025) > 1e-4 and abs(float(coreset_ratio) - 0.03125) > 2e-4)
        or identity.get('weights_sha256') != WEIGHT_SHA
        or identity.get('manifest_sha256') != MANIFEST_SHA
        or identity.get('patchcore_commit') != UPSTREAM
        or not isinstance(cfg, dict)
        or cfg.get('backbone') != 'wide_resnet50_2'
        or cfg.get('weights') != 'IMAGENET1K_V1'
        or cfg.get('layers') != ['layer2', 'layer3']
        or cfg.get('resize') != 256
        or cfg.get('crop') != 224
        or cfg.get('patchsize') != 3
        or cfg.get('k') != 1
        or cfg.get('sampler') != 'approx_greedy_coreset'
        or cfg.get('embedding_dimension') != 1024
        or cfg.get('seed') != 0
        or cfg.get('augmentation') is not False
        or cfg.get('bn_mode') != BC4_BN_MODE
        or cfg.get('tiles') != expected_tiles
        or cfg.get('target_vectors') != expected_vectors
        or cfg.get('coreset_ratio') != coreset_ratio
        or cfg.get('use_backbone_rng_offset') is not True
    ):
        raise ValueError('formal Bc(4) identity mismatch')


def onnx_runtime_available() -> bool:
    if ONNX_MODEL_PATH.is_symlink() or not ONNX_MODEL_PATH.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def available_backends() -> list[str]:
    backends = ['pytorch']
    if onnx_runtime_available():
        backends.insert(0, 'onnx')
    return backends


def resolve_backend(requested: str | None = None) -> str:
    choice = (requested or os.environ.get('PATCHCORE_BACKEND') or 'auto').strip().lower()
    if choice == 'auto':
        return 'onnx' if onnx_runtime_available() else 'pytorch'
    if choice == 'onnx':
        if not onnx_runtime_available():
            raise ValueError('ONNX Runtime 或冻结 ONNX 模型不可用')
        return 'onnx'
    if choice == 'pytorch':
        return 'pytorch'
    raise ValueError(f'unsupported inference backend: {choice}')


def _get_ort_session():
    import onnxruntime as ort

    stat = ONNX_MODEL_PATH.stat()
    key = (str(ONNX_MODEL_PATH), stat.st_mtime_ns, stat.st_size)
    sess = _ORT_CACHE.get(key)
    if sess is None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(ONNX_MODEL_PATH), sess_options=so, providers=['CPUExecutionProvider'])
        _ORT_CACHE.clear()
        _ORT_CACHE[key] = sess
    return sess


def category_bank_metadata(category: str, protocol: str = PROTOCOL_CENTER) -> dict:
    """Read-only summary of a category's frozen memory bank without loading bank.npy."""
    group = protocol_group_dir(category, protocol)
    bank_json = group / 'bank/bank.json'
    bank_npy = group / 'bank/bank.npy'
    if (group.is_symlink() or (group / 'bank').is_symlink()
            or bank_json.is_symlink() or not bank_json.is_file()
            or bank_npy.is_symlink() or not bank_npy.is_file()):
        return {'artifacts_present': False, 'bank_vectors': None, 'bank_dim': None,
                'bank_bytes': None, 'bank_sha256': None}
    meta = json.loads(bank_json.read_text(encoding='utf-8'))
    shape = meta.get('shape') or []
    vectors = int(shape[0]) if len(shape) >= 1 else None
    dim = int(shape[1]) if len(shape) >= 2 else None
    return {
        'artifacts_present': True,
        'bank_vectors': vectors,
        'bank_dim': dim,
        'bank_bytes': int(bank_npy.stat().st_size),
        'bank_sha256': meta.get('bank_file_sha256'),
    }


def fuse_four_window_maps(smoothed_tiles: list[np.ndarray]) -> np.ndarray:
    """Overlap-weighted average fusion of 4 smoothed 224x224 tiles onto a 256x256 canvas."""
    if len(smoothed_tiles) != 4:
        raise ValueError('four-window fusion requires exactly 4 tiles')
    acc = np.zeros((256, 256), dtype=np.float64)
    for (x, y), tile in zip(TILES_C, smoothed_tiles, strict=True):
        arr = np.asarray(tile, dtype=np.float32)
        if arr.shape != (224, 224) or not np.isfinite(arr).all():
            raise ValueError('invalid 224x224 tile anomaly map')
        acc[y:y + 224, x:x + 224] += arr.astype(np.float64)
    return (acc / _ARM_C_WEIGHT_MAP).astype(np.float32)


def topk_mean(canvas: np.ndarray, k: int = AGG2_TOP_K) -> float:
    """Agg-2 image score: mean of top-K pixels on the fused 256x256 anomaly canvas."""
    flat = np.asarray(canvas, dtype=np.float64).ravel()
    if k >= flat.size:
        return float(flat.mean())
    return float(np.mean(np.sort(flat)[-k:]))


class FullShotPredictor:
    def __init__(self, category, *, backend: str | None = None, protocol: str = PROTOCOL_CENTER):
        import torch
        import torchvision
        from .m0_bank import load_bank, sha256_file
        from .patchcore_d1 import load_verified_weights

        started = time.perf_counter()
        if protocol not in PROTOCOLS:
            raise ValueError(f'unsupported protocol: {protocol}')
        resolved_backend = resolve_backend(backend)
        if protocol == PROTOCOL_CENTER:
            group = group_dir(category)
            id_path = group / 'run_identity.json'
            if group.is_symlink() or not group.is_dir() or id_path.is_symlink() or not id_path.is_file():
                raise ValueError("formal M0' identity file missing or symlink")
            identity = json.loads(id_path.read_text(encoding='utf-8'))
            _validate_m0prime_identity(category, identity)
            bank, metadata = load_bank(group / 'bank', identity)
            if bank.shape != (M0PRIME_TARGET_VECTORS[category], 1024):
                raise ValueError("formal M0' bank vector count mismatch")
            bank_type = M0PRIME_BANK_TYPE
        else:
            group = bc4_group_dir(category)
            id_path = group / 'run_identity.json'
            if group.is_symlink() or not group.is_dir() or id_path.is_symlink() or not id_path.is_file():
                raise ValueError('formal Bc(4) identity file missing or symlink')
            identity = json.loads(id_path.read_text(encoding='utf-8'))
            _validate_bc4_identity(category, identity)
            bank, metadata = load_bank(group / 'bank', identity)
            if bank.shape != (BC4_TARGET_VECTORS[category], 1024):
                raise ValueError('formal Bc(4) bank vector count mismatch')
            bank_type = BC4_BANK_TYPE
        weights = ROOT / 'weights/wide_resnet50_2-95faca4d.pth'
        if sha256_file(weights) != WEIGHT_SHA:
            raise ValueError('weight hash mismatch')
        scripts_dir = str(ROOT / 'scripts')
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from stage_a_patchcore import verify_vendor
        verify_vendor(ROOT / 'third_party/patchcore-inspection', ROOT / 'configs/stage_a_vendor_manifest.json')
        vendor_dir = str(ROOT / 'third_party/patchcore-inspection/src')
        if vendor_dir not in sys.path:
            sys.path.insert(0, vendor_dir)
        from patchcore.common import Aggregator, FaissNN, NearestNeighbourScorer, Preprocessing, RescaleSegmentor
        from patchcore.patchcore import PatchCore, PatchMaker
        from patchcore.sampler import IdentitySampler

        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device('cpu')

        self.backend = resolved_backend
        self._ort_session = None
        if resolved_backend == 'onnx':
            self._ort_session = _get_ort_session()
            self._patch_maker = PatchMaker(3, stride=1)
            self._preprocessing = Preprocessing([512, 1024], 1024).eval()
            self._aggregator = Aggregator(target_dim=1024).eval()
            self._scorer = NearestNeighbourScorer(n_nearest_neighbours=1, nn_method=FaissNN(False, 1))
            self._scorer.fit([bank])
            self._segmentor = RescaleSegmentor(device=device, target_size=(224, 224))
            self.model = None
        else:
            backbone = torchvision.models.wide_resnet50_2(weights=None)
            load_verified_weights(backbone, weights, WEIGHT_SHA)
            model = PatchCore(device)
            model.load(backbone=backbone, layers_to_extract_from=['layer2', 'layer3'],
                       device=device, input_shape=(3, 224, 224), pretrain_embed_dimension=1024,
                       target_embed_dimension=1024, patchsize=3, anomaly_score_num_nn=1,
                       featuresampler=IdentitySampler(), nn_method=FaissNN(False, 1))
            model.anomaly_scorer.fit([bank])
            self.model = model
            self._patch_maker = model.patch_maker
            self._preprocessing = model.forward_modules['preprocessing']
            self._aggregator = model.forward_modules['preadapt_aggregator']
            self._scorer = model.anomaly_scorer
            self._segmentor = model.anomaly_segmentor

        self.category = category
        self.protocol = protocol
        self.bank_type = bank_type
        self.bank_sha256 = metadata['bank_file_sha256']
        self.bank_vectors = int(bank.shape[0])
        self.bank_bytes = int(bank.nbytes)
        self.load_seconds = time.perf_counter() - started

    def _predict_tile_onnx(self, crop_224: Image.Image) -> dict:
        import torch
        import torch.nn.functional as F
        from .patchcore_d1 import PREPROCESS, d1_tensor

        tensor = d1_tensor(crop_224, PREPROCESS)
        started = time.perf_counter()
        l2_np, l3_np = self._ort_session.run(['layer2', 'layer3'], {'input': tensor.numpy()})
        feats = [torch.from_numpy(l2_np), torch.from_numpy(l3_np)]
        with torch.no_grad():
            patched = [self._patch_maker.patchify(x, return_spatial_info=True) for x in feats]
            patch_shapes = [x[1] for x in patched]
            features = [x[0] for x in patched]
            ref_num_patches = patch_shapes[0]
            for i in range(1, len(features)):
                _f = features[i]
                pd = patch_shapes[i]
                _f = _f.reshape(_f.shape[0], pd[0], pd[1], *_f.shape[2:])
                _f = _f.permute(0, -3, -2, -1, 1, 2)
                perm_base = _f.shape
                _f = _f.reshape(-1, *_f.shape[-2:])
                _f = F.interpolate(_f.unsqueeze(1), size=(ref_num_patches[0], ref_num_patches[1]),
                                   mode='bilinear', align_corners=False)
                _f = _f.squeeze(1).reshape(*perm_base[:-2], ref_num_patches[0], ref_num_patches[1])
                _f = _f.permute(0, -2, -1, 1, 2, 3)
                _f = _f.reshape(len(_f), -1, *_f.shape[-3:])
                features[i] = _f
            features = [x.reshape(-1, *x.shape[-3:]) for x in features]
            features = self._preprocessing(features)
            features = self._aggregator(features)
            feat_np = features.detach().cpu().numpy()

            scores, distances, indices = self._scorer.predict([feat_np])
            h, w = patch_shapes[0]
            distances, indices = np.asarray(distances), np.asarray(indices)
            scores = np.asarray(scores)
            k = self._scorer.n_nearest_neighbours
            if distances.shape != (h * w, k) or indices.shape != (h * w, k) or scores.size != h * w:
                raise ValueError('patch grid / distance dimensions disagree')
            grid = scores.reshape(h, w)
            unsmoothed = F.interpolate(torch.as_tensor(grid)[None, None].float(),
                                       size=(224, 224), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
            smoothed = np.asarray(self._segmentor.convert_to_segmentation(grid[None])[0], dtype=np.float32)
            values = [distances, grid, unsmoothed, smoothed]
            if (indices < 0).any() or any(not np.isfinite(a).all() for a in values) or not np.allclose(grid.ravel(), distances.mean(axis=1)):
                raise ValueError('nonfinite or inconsistent distances')
        model_seconds = time.perf_counter() - started
        return {
            'neighbor_distances': distances.reshape(h, w, k),
            'neighbor_indices': indices.reshape(h, w, k),
            'patch_scores': grid,
            'upsampled': unsmoothed,
            'smoothed': smoothed,
            'image_score': float(grid.max()),
            'model_seconds': float(model_seconds),
        }

    def _predict_tile(self, crop_224: Image.Image) -> dict:
        if self.backend == 'onnx':
            return self._predict_tile_onnx(crop_224)
        from .patchcore_d1 import PREPROCESS, predict_d1
        return predict_d1(self.model, crop_224, PREPROCESS)

    def predict(self, image, *, already_d1=False):
        if self.protocol != PROTOCOL_CENTER:
            raise ValueError('center224 predict() requires protocol="center224" (M0 bank)')
        from .domains import d1_image
        crop = image.convert('RGB') if already_d1 else d1_image(image)
        stages = self._predict_tile(crop)
        return crop, stages

    def predict_four_window(self, image: Image.Image):
        """Bc(4)-bank overlapping four-window inference + Agg-2 (K=256) on 256x256 canvas."""
        if self.protocol != PROTOCOL_FOUR_WINDOW:
            raise ValueError('predict_four_window() requires protocol="four_window_agg2" (Bc(4) bank)')
        canvas = image.convert('RGB').resize((256, 256), Image.Resampling.BILINEAR)
        tiles = [canvas.crop((x, y, x + 224, y + 224)) for x, y in TILES_C]
        tile_scores = []
        smoothed_tiles = []
        model_seconds = 0.0
        for tile in tiles:
            st = self._predict_tile(tile)
            tile_scores.append(float(st['image_score']))
            smoothed_tiles.append(np.asarray(st['smoothed'], dtype=np.float32))
            model_seconds += float(st.get('model_seconds', 0.0))
        fused_256 = fuse_four_window_maps(smoothed_tiles)
        agg2_score = topk_mean(fused_256, AGG2_TOP_K)
        return canvas, {
            'image_score': float(agg2_score),
            'smoothed': fused_256,
            'tile_scores': tile_scores,
            'agg0_score': float(max(tile_scores)),
            'agg1_score': float(fused_256.max()),
            'model_seconds': float(model_seconds),
        }
