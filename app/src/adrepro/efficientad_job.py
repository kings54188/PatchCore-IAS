"""Offline, fail-closed EfficientAD job orchestration.

Requires explicit local teacher and penalty assets. No network or implicit model
weights are used. CPU development only; actual training needs separate approval.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import os
import random
import re
import time
import subprocess
import sys
from pathlib import Path, PurePosixPath
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from .domains import validate_d1_view
from .efficientad_checkpoint import save_checkpoint, restore_checkpoint
from .efficientad_d1 import split_normal_train, load_teacher_strict, teacher_statistics, make_training_optimizer, train_step, calibrate_model
from .fewshot_state import RunState, _atomic, _bytes


def _digest(data): return hashlib.sha256(data).hexdigest()


def _read_file(path, expected=None):
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise ValueError(f'missing or symlinked file: {path}')
    data = path.read_bytes()
    if expected is not None and _digest(data) != expected: raise ValueError(f'file SHA256 mismatch: {path}')
    return data


def _safe_relative(value):
    p = PurePosixPath(value)
    if p.is_absolute() or '..' in p.parts or str(p) != value or not p.parts:
        raise ValueError('unsafe manifest path')
    return p


class _EfficientState(RunState):
    def finish(self, status):
        if status != 'complete': return super().finish(status)
        if self.inspect or self.state['status'] != 'running': raise ValueError('invalid state transition')
        self.verify()
        required = {'split.json', 'penalty_manifest.json', 'teacher_statistics.json',
                    'calibration.json', 'final/checkpoint.pt', 'final/metadata.json', 'completion.json'}
        if not required <= set(self.state['files']): raise ValueError('missing EfficientAD outputs')
        self.state['status'] = 'complete'; _atomic(self.root / 'state.json', _bytes(self.state))


def _write_registered(state, name, data):
    path = state.root / name
    with path.open('xb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    state.register(name)


def _checkpoint(state, name, identity, step, model, optimizer, scheduler, sampler, elapsed):
    save_checkpoint(state.root / name, identity, step, model, optimizer, scheduler, sampler,
                    extra={'measured_step_seconds': elapsed})
    state.register_many([f'{name}/checkpoint.pt', f'{name}/metadata.json'])


def _penalty_tensor(root, item):
    rel = _safe_relative(item['path']); path = root / str(rel)
    if not path.resolve().is_relative_to(root.resolve()): raise ValueError('penalty file escapes root')
    data = _read_file(path, item['sha256'])
    with Image.open(io.BytesIO(data)) as im:
        image = im.convert('RGB')
        transform = transforms.Compose([transforms.Resize((512, 512)), transforms.RandomGrayscale(p=.3),
                                        transforms.CenterCrop((256, 256)), transforms.ToTensor()])
        return transform(image).unsqueeze(0)


def _training_image(root, record):
    rel = _safe_relative(record['id'])
    if len(rel.parts) != 3 or rel.parts[:2] != ('train', 'good'):
        raise ValueError('training image must be train/good')
    path = root / str(rel)
    if not path.resolve().is_relative_to(root.resolve()): raise ValueError('D1 image escapes root')
    data = _read_file(path, record['d1_sha256'])
    with Image.open(io.BytesIO(data)) as im: return im.convert('RGB')


def run_job(out, d1_category, manifest, split_file, teacher_file, teacher_sha256,
            penalty_manifest, penalty_root, *, purpose, authorized=False, accept_provisional=False,
            resume=False, confirm_resume=False, checkpoint_every=1000, hook=None,
            synthetic_steps=None, synthetic_channels=None, teacher_source=None, backend='cpu', gpu_authorized=False):
    """Run a guarded job; smoke=200, formal=70000. GPU is unvalidated."""
    if not authorized: raise ValueError('separate explicit training authorization required')
    if resume and not confirm_resume: raise ValueError('resume requires human confirmation')
    if not accept_provisional: raise ValueError('provisional split requires explicit acceptance')
    if not isinstance(teacher_source, str) or not teacher_source.strip():
        raise ValueError('teacher provenance source required')
    if backend not in ('cpu', 'gpu') or (backend == 'cpu' and gpu_authorized):
        raise ValueError('invalid or conflicting backend')
    if backend == 'gpu':
        if not gpu_authorized: raise ValueError('GPU requires separate explicit authorization')
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    device = torch.device('cuda:0' if backend == 'gpu' else 'cpu')
    if purpose == 'smoke': target = 200
    elif purpose == 'formal': target = 70000
    elif purpose == 'synthetic_test' and isinstance(synthetic_steps, int) and 1 <= synthetic_steps <= 5:
        target = synthetic_steps
    else: raise ValueError('invalid or unsupported training purpose')
    channels = synthetic_channels if purpose == 'synthetic_test' else 384
    if not isinstance(channels, int) or channels <= 0: raise ValueError('invalid synthetic channels')
    if not isinstance(checkpoint_every, int) or checkpoint_every < 1: raise ValueError('invalid checkpoint interval')
    out, d1_root, penalty_root = Path(out), Path(d1_category), Path(penalty_root)
    if d1_root.resolve().is_relative_to(penalty_root.resolve()) or penalty_root.resolve().is_relative_to(d1_root.resolve()):
        raise ValueError('penalty data must be separate from D1 data')
    for source in (d1_root, penalty_root):
        if out.resolve().is_relative_to(source.resolve()) or source.resolve().is_relative_to(out.resolve()):
            raise ValueError('output must be separate from input roots')
    for source in (Path(manifest), Path(split_file), Path(teacher_file), Path(penalty_manifest)):
        if source.resolve().is_relative_to(out.resolve()):
            raise ValueError('output must not contain an input file')
    if resume and any((out / name).is_symlink() or not (out / name).is_file() for name in ('state.json', 'identity.json', '.lock')):
        raise ValueError('resume requires an existing registered job')
    split_bytes = _read_file(split_file); report = json.loads(split_bytes)
    side = validate_d1_view(d1_root); side_sha = _digest((d1_root / 'd1_view.json').read_bytes())
    manifest_bytes = _read_file(manifest); manifest_sha = _digest(manifest_bytes)
    if (report.get('schema') != 'efficientad-d1-provisional-split-v1' or report.get('category') != side.get('category')
        or report.get('frozen_manifest_sha256') != manifest_sha or side.get('manifest_sha256') != manifest_sha
        or report.get('d1_sidecar_sha256') != side_sha):
        raise ValueError('split, D1 and frozen manifest identity mismatch')
    rows = list(csv.DictReader(io.StringIO(manifest_bytes.decode('utf-8-sig'), newline='')))
    if not rows or any(r['split'] not in ('train', 'val') for r in rows): raise ValueError('unauthorized manifest split')
    rows = [r for r in rows if r['category'] == side['category']]
    split = split_normal_train(rows, side, seed=42)
    if report.get('split') != split: raise ValueError('train/calibration split mismatch')
    penalty_bytes = _read_file(penalty_manifest); penalty = json.loads(penalty_bytes)
    if (penalty.get('schema') != 'offline-penalty-manifest-v1' or not penalty.get('source')
        or not isinstance(penalty.get('files'), list) or not penalty['files']):
        raise ValueError('explicit offline penalty manifest required')
    seen = set()
    target_hashes = {r[k] for r in split['train'] + split['calibration'] for k in ('source_sha256', 'd1_sha256')}
    for item in penalty['files']:
        rel = _safe_relative(item['path']); path = penalty_root / str(rel)
        if str(rel) in seen or not path.resolve().is_relative_to(penalty_root.resolve()):
            raise ValueError('duplicate or unsafe penalty file')
        if item['sha256'] in target_hashes: raise ValueError('penalty file overlaps target train/calibration')
        seen.add(str(rel)); _read_file(path, item['sha256'])
    _read_file(teacher_file, teacher_sha256)
    if isinstance(teacher_sha256, str) and len(teacher_sha256) != 64: raise ValueError('invalid teacher identity')
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize
    from anomalib.models.image.efficient_ad import torch_model as anomalib_source
    import anomalib
    import torchvision
    import PIL
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    model = EfficientAdModel(teacher_out_channels=channels, model_size=EfficientAdModelSize.S).to(device)
    load_teacher_strict(model, teacher_file, teacher_sha256)
    optimizer, scheduler = make_training_optimizer(model); sampler = random.Random(42)
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    source_files = [Path(__file__), Path(__file__).with_name('efficientad_d1.py'), Path(__file__).with_name('efficientad_checkpoint.py'),
                    Path(__file__).with_name('fewshot_state.py'), Path(anomalib_source.__file__)]
    identity = {'schema': 'efficientad-offline-job-v1', 'category': side['category'], 'domain': 'd1',
                'split_sha256': _digest(split_bytes), 'd1_sidecar_sha256': side_sha, 'manifest_sha256': manifest_sha,
                'teacher_sha256': teacher_sha256, 'teacher_source': teacher_source, 'penalty_manifest_sha256': _digest(penalty_bytes),
                'penalty_mode': 'enabled', 'penalty_source': penalty['source'], 'seed': 42,
                'purpose': purpose, 'target_steps': target, 'channels': channels,
                'optimizer': 'Adam lr=1e-4 weight_decay=1e-5; StepLR 66500 gamma=0.1',
                'sampling': 'train deterministic shuffled epochs; penalty deterministic random with replacement',
                'preprocess': 'D1 224->256 bilinear; penalty resize512 random grayscale 0.3 centercrop256',
                'anomalib_version': anomalib.__version__, 'backend': backend, 'code_commit': commit,
                'source_sha256': {p.name: _digest(p.read_bytes()) for p in source_files},
                'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__,
                'numpy_version': np.__version__, 'pillow_version': PIL.__version__, 'python_version': sys.version.split()[0],
                'checkpoint_every': checkpoint_every}
    state = _EfficientState(out, identity, resume=resume); on = hook or (lambda event, step: None)
    try:
        state.start()
        if backend == 'gpu': torch.cuda.reset_peak_memory_stats(device)
        for name, data in (('split.json', split_bytes), ('penalty_manifest.json', penalty_bytes)):
            if name not in state.state['files']: _write_registered(state, name, data)
        ckpt_names = sorted({p.split('/')[0] for p in state.state['files'] if re.fullmatch(r'checkpoint-[0-9]{6}/metadata.json', p)})
        if ckpt_names:
            step, extra = restore_checkpoint(out / ckpt_names[-1], identity, model, optimizer, scheduler, sampler, return_extra=True)
            elapsed = extra['measured_step_seconds']
        else:
            if 'teacher_statistics.json' in state.state['files']:
                stats_record = json.loads((out / 'teacher_statistics.json').read_bytes())
                if stats_record.get('sources') != split['train']: raise ValueError('teacher statistics source mismatch')
                with torch.no_grad():
                    model.mean_std['mean'].copy_(torch.tensor(stats_record['mean']).reshape_as(model.mean_std['mean']))
                    model.mean_std['std'].copy_(torch.tensor(stats_record['std']).reshape_as(model.mean_std['std']))
            else:
                stats = teacher_statistics(model, d1_root, split['train'])
                with torch.no_grad():
                    model.mean_std['mean'].copy_(stats['mean']); model.mean_std['std'].copy_(stats['std'])
                stats_record = {'sources': stats['sources'], 'statistic': stats['statistic'],
                                'mean': stats['mean'].flatten().tolist(), 'std': stats['std'].flatten().tolist()}
                _write_registered(state, 'teacher_statistics.json', _bytes(stats_record))
            step, elapsed = 0, 0.0
            _checkpoint(state, 'checkpoint-000000', identity, step, model, optimizer, scheduler, sampler, elapsed)
        while step < target:
            epoch, offset = divmod(step, len(split['train']))
            order = list(split['train']); random.Random(42 + epoch).shuffle(order)
            if backend == 'gpu': torch.cuda.synchronize(device)
            started = time.perf_counter()
            image = _training_image(d1_root, order[offset])
            penalty_batch = _penalty_tensor(penalty_root, penalty['files'][sampler.randrange(len(penalty['files']))])
            train_step(model, optimizer, scheduler, image, penalty_batch)
            if backend == 'gpu': torch.cuda.synchronize(device)
            elapsed += time.perf_counter() - started; step += 1
            if step % checkpoint_every == 0 or step == target:
                _checkpoint(state, f'checkpoint-{step:06d}', identity, step, model, optimizer, scheduler, sampler, elapsed)
            on('after_step', step)
        if 'calibration.json' not in state.state['files']:
            calibration = calibrate_model(model, d1_root, split)
            _write_registered(state, 'calibration.json', _bytes(calibration))
        if 'final/checkpoint.pt' not in state.state['files']:
            # A resumed post-calibration job reconstructs installed quantiles from the registered report.
            if 'calibration.json' in state.state['files']:
                q = json.loads((out / 'calibration.json').read_bytes())['quantiles']
                with torch.no_grad():
                    for key, value in q.items(): model.quantiles[key].fill_(value)
            _checkpoint(state, 'final', identity, step, model, optimizer, scheduler, sampler, elapsed)
        if 'completion.json' not in state.state['files']:
            completion = {'status': 'complete', 'identity': identity, 'iterations': step,
                          'measured_step_seconds': elapsed, 'timing_scope': 'sum of image read, augmentation and synchronized backend optimizer steps; excludes checkpoints and calibration',
                          'synthetic_model': purpose == 'synthetic_test'}
            if backend == 'gpu':
                completion.update(gpu_name=torch.cuda.get_device_name(device), cuda_version=torch.version.cuda,
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                    gpu_memory_scope='PyTorch allocator only; excludes external allocations')
            _write_registered(state, 'completion.json', _bytes(completion))
        state.finish('complete')
        return out / 'completion.json'
    except BaseException:
        try: state.finish('failed')
        except Exception: pass
        raise
    finally:
        state.close()
