"""Verified offline EfficientAD checkpoint-to-D1 inference.

The checkpoint registry detects mixing or modification, not a malicious actor
able to rewrite the entire registry. No training or weight downloads occur.
"""
from __future__ import annotations
import hashlib
import io
import json
import subprocess
from pathlib import Path
import torch

from .d1_inference import run_d1, sha
from .domains import validate_d1_view
from .efficientad_checkpoint import _canonical
from .efficientad_d1 import predict_d1
from .fewshot_state import RunState

REQUIRED = {'split.json', 'penalty_manifest.json', 'teacher_statistics.json', 'calibration.json',
            'final/checkpoint.pt', 'final/metadata.json', 'completion.json'}


def inference_source_hashes():
    from anomalib.models.image.efficient_ad import torch_model
    root = Path(__file__).resolve().parent
    paths = [Path(__file__), root / 'efficientad_d1.py', root / 'd1_inference.py', Path(torch_model.__file__)]
    return {p.name: sha(p.read_bytes()) for p in paths}


def inspect_job(job_dir, category_dir):
    """Read and hash-check a completed job without trusting caller-provided digests."""
    job = Path(job_dir)
    if job.is_symlink() or not job.is_dir(): raise ValueError('invalid training job')
    for name in ('identity.json', 'state.json', '.lock'):
        if (job / name).is_symlink() or not (job / name).is_file(): raise ValueError('missing job metadata')
    identity_bytes = (job / 'identity.json').read_bytes()
    identity = json.loads(identity_bytes)
    state = RunState(job, identity, resume=True, inspect=True)
    try:
        if state.state['status'] != 'complete' or not REQUIRED <= set(state.state['files']):
            raise ValueError('completed registered job required')
        files = dict(state.state['files'])
        meta = json.loads((job / 'final/metadata.json').read_bytes())
        completion = json.loads((job / 'completion.json').read_bytes())
        side = validate_d1_view(category_dir)
        side_sha = sha((Path(category_dir) / 'd1_view.json').read_bytes())
        purpose = identity.get('purpose')
        if (identity.get('schema') != 'efficientad-offline-job-v1' or identity.get('domain') != 'd1'
            or identity.get('category') != side['category'] or identity.get('d1_sidecar_sha256') != side_sha
            or identity.get('manifest_sha256') != side.get('manifest_sha256')
            or purpose not in ('formal', 'smoke', 'synthetic_test')
            or completion.get('identity') != identity or completion.get('status') != 'complete'
            or completion.get('iterations') != identity.get('target_steps')
            or meta.get('step') != identity.get('target_steps')
            or meta.get('schema') != 'efficientad-checkpoint-v1'
            or meta.get('identity_sha256') != hashlib.sha256(_canonical(identity)).hexdigest()
            or meta.get('checkpoint_sha256') != files['final/checkpoint.pt']
            or files['split.json'] != identity.get('split_sha256')
            or files['penalty_manifest.json'] != identity.get('penalty_manifest_sha256')
            or identity.get('penalty_mode') != 'enabled'):
            raise ValueError('training job identity mismatch')
        if purpose == 'formal' and (identity.get('target_steps') != 70000 or identity.get('channels') != 384):
            raise ValueError('formal training protocol mismatch')
        if purpose == 'smoke' and (identity.get('target_steps') != 200 or identity.get('channels') != 384):
            raise ValueError('smoke training protocol mismatch')
        if completion.get('synthetic_model') != (purpose == 'synthetic_test'):
            raise ValueError('training job synthetic identity mismatch')
        return {'job_dir': str(job.resolve()), 'job_identity': identity,
                'identity_sha256': sha(identity_bytes), 'checkpoint_sha256': files['final/checkpoint.pt'],
                'completion_sha256': files['completion.json'], 'd1_sidecar_sha256': side_sha}
    finally:
        state.close()


def run_predictions(job_dir, category_dir, output, *, backend='cpu', gpu_authorized=False, allow_synthetic=False):
    """Load the exact registered checkpoint strictly and predict the verified D1 val images."""
    if backend not in ('cpu', 'gpu') or (backend == 'cpu' and gpu_authorized): raise ValueError('invalid backend')
    if backend == 'gpu':
        if not gpu_authorized: raise ValueError('GPU requires separate explicit authorization')
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no CPU fallback')
    record = inspect_job(job_dir, category_dir); identity = record['job_identity']
    if identity['purpose'] == 'synthetic_test' and not allow_synthetic:
        raise ValueError('synthetic job requires explicit test permission')
    if Path(output).resolve().is_relative_to(Path(job_dir).resolve()):
        raise ValueError('prediction output must be outside training job')
    from anomalib.models.image.efficient_ad.torch_model import EfficientAdModel, EfficientAdModelSize
    from anomalib.models.image.efficient_ad import torch_model as source
    if sha(Path(source.__file__).read_bytes()) != identity.get('source_sha256', {}).get('torch_model.py'):
        raise ValueError('actual Anomalib model source differs from training')
    payload = (Path(job_dir) / 'final/checkpoint.pt').read_bytes()
    if sha(payload) != record['checkpoint_sha256']: raise ValueError('checkpoint changed after inspection')
    saved = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
    if saved.get('identity') != identity or saved.get('step') != identity['target_steps']:
        raise ValueError('checkpoint payload identity mismatch')
    model = EfficientAdModel(teacher_out_channels=identity['channels'], model_size=EfficientAdModelSize.S)
    model.load_state_dict(saved['model'], strict=True)
    weights_buffer = io.BytesIO()
    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, weights_buffer)
    model_bytes = weights_buffer.getvalue()
    device = torch.device('cuda:0' if backend == 'gpu' else 'cpu'); model.to(device).eval()
    if backend == 'gpu': torch.cuda.reset_peak_memory_stats(device)
    config = {'adapter': 'adrepro.efficientad_inference.run_predictions', 'job': record,
              'model_variant': 'synthetic_test' if identity['purpose'] != 'formal' else 'efficientad_s',
              'backend': backend, 'geometry': 'D1 RGB224 then resize256 bilinear for EfficientAD',
              'model_file': 'model_weights.pt', 'model_sha256': sha(model_bytes), 'model_bytes': len(model_bytes),
              'timing_scope': {'model_seconds': 'synchronized Anomalib forward only',
                               'inference_seconds': 'D1 preprocessing, synchronized forward and map conversion',
                               'end_to_end_seconds': 'file read, inference and map write'},
              'source_sha256': inference_source_hashes(),
              'code_commit': subprocess.check_output(['git', '-C', str(Path(__file__).resolve().parents[2]),
                                                       'rev-parse', 'HEAD'], text=True).strip()}
    def telemetry():
        if backend == 'cpu': return {'backend': 'cpu', 'gpu_memory_scope': 'CPU; not measured'}
        return {'backend': 'gpu', 'gpu_name': torch.cuda.get_device_name(device), 'cuda_version': torch.version.cuda,
                'torch_peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'torch_peak_reserved_bytes': torch.cuda.max_memory_reserved(device),
                'gpu_memory_scope': 'PyTorch allocator only'}
    sync = (lambda: torch.cuda.synchronize(device)) if backend == 'gpu' else None
    result = run_d1(category_dir, output, 'm1_efficientad', config,
                    lambda image: predict_d1(model, image, include_model_time=True),
                    synchronize=sync, telemetry=telemetry)
    with (Path(output) / 'model_weights.pt').open('xb') as f:
        f.write(model_bytes)
    return result
