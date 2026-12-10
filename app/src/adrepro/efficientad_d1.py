"""Offline EfficientAD D1 preparation (Anomalib model, not author code).

No training, downloads, or checkpoint resumption are performed here. The
caller must supply an already calibrated model; missing calibration fails closed.
"""
from __future__ import annotations
import hashlib
import io
import math
import random
import time
from pathlib import Path, PurePosixPath
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def split_normal_train(rows, sidecar, seed=42):
    """Deterministic train/calibration partition drawn solely from frozen train/good."""
    if seed != 42: raise ValueError('split protocol requires seed 42')
    train = sorted((r for r in rows if r['split'] == 'train'), key=lambda r: r['image'])
    if len(train) < 2 or any(r['label'] != '0' or r['defect_type'] != 'good' for r in train):
        raise ValueError('at least two normal training images required')
    if len({r['image'] for r in train}) != len(train): raise ValueError('duplicate training image')
    for r in train:
        path = PurePosixPath(r['image'])
        if path.is_absolute() or '..' in path.parts or len(path.parts) != 3 or path.parts[:2] != ('train', 'good'):
            raise ValueError('invalid training image path')
        item = sidecar['files'].get(r['image'])
        if not item or item.get('source_sha256') != r['image_sha256'] or item.get('kind') != 'image':
            raise ValueError('training source identity mismatch')
    shuffled = list(train); random.Random(seed).shuffle(shuffled)
    n_cal = max(1, math.ceil(len(shuffled) * .1))
    if n_cal >= len(shuffled): raise ValueError('empty training partition')
    def encode(subset):
        return [{'id': r['image'], 'source_sha256': r['image_sha256'],
                 'd1_sha256': sidecar['files'][r['image']]['derived_sha256']} for r in subset]
    return {'seed': seed, 'policy': 'shuffle sorted train/good with Python Random(42); calibration ceil(10%)',
            'train': encode(shuffled[n_cal:]), 'calibration': encode(shuffled[:n_cal])}


def load_teacher_strict(model, path, expected_sha256):
    """Load the exact hashed local teacher bytes; no network fallbacks."""
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise ValueError('teacher weights missing or symlink')
    data = path.read_bytes(); actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256: raise ValueError('teacher SHA256 mismatch')
    model.teacher.load_state_dict(torch.load(io.BytesIO(data), map_location='cpu', weights_only=True), strict=True)
    model.teacher.eval()
    return actual


def calibration_quantiles(calibration_records, maps_by_id):
    """Compute q0.9/q0.995 using exactly the separately selected normal IDs."""
    ids = [r['id'] for r in calibration_records]
    if not ids or len(set(ids)) != len(ids) or set(ids) != set(maps_by_id):
        raise ValueError('calibration map IDs mismatch')
    branches = [[], []]
    for record in calibration_records:
        path = PurePosixPath(record['id'])
        sha = record['d1_sha256']
        if (path.is_absolute() or '..' in path.parts or len(path.parts) != 3 or path.parts[:2] != ('train', 'good')
            or not isinstance(sha, str) or len(sha) != 64 or any(c not in '0123456789abcdef' for c in sha)):
            raise ValueError('calibration source must be frozen train/good')
        pair = maps_by_id[record['id']]
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('two EfficientAD map branches required')
        for i, value in enumerate(pair):
            arr = np.asarray(value, dtype=np.float32)
            if arr.shape != (256, 256) or not np.isfinite(arr).all():
                raise ValueError('calibration maps must be finite 256x256 arrays')
            branches[i].append(arr.ravel())
    result = {}
    for name, chunks in zip(('st', 'ae'), branches):
        values = np.concatenate(chunks)
        low, high = np.quantile(values, [0.9, 0.995])
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError('degenerate calibration range')
        result['qa_' + name] = float(low); result['qb_' + name] = float(high)
    return {'quantiles': result, 'quantile_levels': [0.9, 0.995], 'sources': calibration_records,
            'geometry': 'D1 224 RGB resized to 256x256; upstream maps on 256 grid'}


def d1_batch(image, device='cpu'):
    if not isinstance(image, Image.Image) or image.mode != 'RGB' or image.size != (224, 224):
        raise ValueError('EfficientAD D1 input must be RGB 224x224')
    pixels = np.array(image.resize((256, 256), Image.Resampling.BILINEAR), copy=True)
    return torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float().div(255).to(device)


def teacher_statistics(model, d1_category, train_records):
    """Compute teacher channel statistics only from verified train partition."""
    root = Path(d1_category)
    if root.is_symlink() or not root.is_dir() or not train_records:
        raise ValueError('invalid D1 training view or empty training records')
    ids = [r['id'] for r in train_records]
    if len(set(ids)) != len(ids): raise ValueError('duplicate training image')
    count = 0; total = None; square = None
    device = next(model.teacher.parameters(), torch.empty(0)).device
    model.teacher.eval()
    with torch.inference_mode():
        for record in train_records:
            rel = PurePosixPath(record['id'])
            if rel.is_absolute() or '..' in rel.parts or len(rel.parts) != 3 or rel.parts[:2] != ('train', 'good'):
                raise ValueError('teacher statistics require train/good images')
            path = root / str(rel)
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('invalid training image')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record['d1_sha256']:
                raise ValueError('training image hash mismatch')
            with Image.open(io.BytesIO(data)) as im:
                features = model.teacher(d1_batch(im.convert('RGB'), device)).double()
            if features.ndim != 4 or features.shape[0] != 1 or not torch.isfinite(features).all():
                raise ValueError('invalid teacher features')
            summed = features.sum(dim=(0, 2, 3)); squared = (features ** 2).sum(dim=(0, 2, 3))
            total = summed if total is None else total + summed
            square = squared if square is None else square + squared
            count += features.shape[0] * features.shape[2] * features.shape[3]
    mean = total / count; variance = square / count - mean ** 2
    if (variance <= 0).any() or not torch.isfinite(variance).all():
        raise ValueError('degenerate teacher channel variance')
    return {'mean': mean.float().reshape(1, -1, 1, 1), 'std': variance.sqrt().float().reshape(1, -1, 1, 1),
            'sources': train_records, 'statistic': 'population channel mean and standard deviation'}


def calibrate_model(model, d1_category, split):
    """Compute and install normalization quantiles from verified normal D1 files."""
    if not isinstance(split, dict) or split.get('seed') != 42:
        raise ValueError('validated seed-42 train/calibration split required')
    train_records, calibration_records = split.get('train', []), split.get('calibration', [])
    train_ids = [r['id'] for r in train_records]; calibration_ids = [r['id'] for r in calibration_records]
    if (not train_ids or not calibration_ids or len(set(train_ids)) != len(train_ids)
        or len(set(calibration_ids)) != len(calibration_ids) or set(train_ids) & set(calibration_ids)):
        raise ValueError('training and calibration partitions must be nonempty and disjoint')
    for image_id in train_ids:
        path = PurePosixPath(image_id)
        if path.is_absolute() or '..' in path.parts or len(path.parts) != 3 or path.parts[:2] != ('train', 'good'):
            raise ValueError('training partition must contain train/good images')
    root = Path(d1_category)
    if root.is_symlink() or not root.is_dir() or not calibration_records:
        raise ValueError('invalid D1 calibration view or empty calibration records')
    std = model.mean_std['std'].detach()
    if not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError('teacher feature normalization required before calibration')
    maps = {}; device = next(model.parameters()).device; model.eval()
    with torch.inference_mode():
        for record in calibration_records:
            rel = PurePosixPath(record['id'])
            if rel.is_absolute() or '..' in rel.parts or len(rel.parts) != 3 or rel.parts[:2] != ('train', 'good'):
                raise ValueError('calibration requires train/good images')
            path = root / str(rel)
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError('invalid calibration image')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != record['d1_sha256']:
                raise ValueError('calibration image hash mismatch')
            with Image.open(io.BytesIO(data)) as im:
                branches = model.get_maps(d1_batch(im.convert('RGB'), device), normalize=False)
            if len(branches) != 2 or any(tuple(x.shape) != (1, 1, 256, 256) for x in branches):
                raise ValueError('invalid EfficientAD calibration map shape')
            maps[record['id']] = tuple(x[0, 0].detach().cpu().numpy() for x in branches)
    report = calibration_quantiles(calibration_records, maps)
    with torch.no_grad():
        for key, value in report['quantiles'].items(): model.quantiles[key].fill_(value)
    return report


def make_training_optimizer(model):
    """Anomalib paper-reference settings; caller must manage total step count."""
    model.teacher.requires_grad_(False); model.teacher.eval()
    params = list(model.student.parameters()) + list(model.ae.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=66500, gamma=.1)
    return optimizer, scheduler


def train_step(model, optimizer, scheduler, image, penalty_batch):
    """One Anomalib loss step; real, separately sourced penalty input is mandatory."""
    if penalty_batch is None:
        raise ValueError('ImageNet penalty data missing; no silent penalty disable')
    device = next(model.parameters()).device
    batch = d1_batch(image, device)
    if not isinstance(penalty_batch, torch.Tensor) or tuple(penalty_batch.shape) != (1, 3, 256, 256):
        raise ValueError('expected explicit penalty batch of shape 1x3x256x256')
    penalty = penalty_batch.to(device)
    if not torch.isfinite(penalty).all() or (penalty < 0).any() or (penalty > 1).any():
        raise ValueError('invalid penalty pixel range')
    if any(p.requires_grad for p in model.teacher.parameters()):
        raise ValueError('teacher must be frozen')
    model.train(); model.teacher.eval(); optimizer.zero_grad(set_to_none=True)
    losses = model(batch, penalty)
    if not isinstance(losses, tuple) or len(losses) != 3 or any(not torch.isfinite(x).all() for x in losses):
        raise ValueError('invalid EfficientAD losses')
    total = sum(losses); total.backward(); optimizer.step(); scheduler.step()
    return {'teacher_student': float(losses[0].detach().cpu()), 'autoencoder': float(losses[1].detach().cpu()),
            'student_autoencoder': float(losses[2].detach().cpu()), 'total': float(total.detach().cpu()),
            'penalty': 'enabled; caller must record and verify source'}


def predict_d1(model, image, *, include_model_time=False):
    """Run calibrated Anomalib EfficientAD on a 256 resize of a D1 image."""
    if not isinstance(image, Image.Image) or image.mode != 'RGB' or image.size != (224, 224):
        raise ValueError('EfficientAD D1 input must be RGB 224x224')
    q = model.quantiles
    required = ('qa_st', 'qb_st', 'qa_ae', 'qb_ae')
    vals = [float(q[k].detach().cpu()) for k in required]
    if not all(math.isfinite(v) for v in vals) or vals[1] <= vals[0] or vals[3] <= vals[2]:
        raise ValueError('valid calibration quantiles are required')
    std = model.mean_std['std'].detach()
    if not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError('valid teacher feature normalization required')
    batch = d1_batch(image, next(model.parameters()).device)
    model.eval()
    with torch.inference_mode():
        if batch.device.type == 'cuda': torch.cuda.synchronize(batch.device)
        started = time.perf_counter()
        result = model(batch)
        if batch.device.type == 'cuda': torch.cuda.synchronize(batch.device)
        model_seconds = time.perf_counter() - started
        score = float(result.pred_score.reshape(-1)[0].cpu())
        anomaly = F.interpolate(result.anomaly_map, size=(224, 224), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
    if not math.isfinite(score) or anomaly.shape != (224, 224) or not np.isfinite(anomaly).all():
        raise ValueError('invalid EfficientAD prediction')
    return (score, anomaly, model_seconds) if include_model_time else (score, anomaly)
