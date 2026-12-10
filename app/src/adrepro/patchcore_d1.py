"""PatchCore D1 tensor adapter: no spatial transform after D1 derivation."""
from __future__ import annotations

import numpy as np
import torch
import hashlib
import io
import time
from pathlib import Path
from PIL import Image
from .patchcore_export import predict_stages

PREPROCESS = {'input_size': [224, 224], 'resize': None, 'crop': None,
              'color': 'RGB', 'scale': 'uint8/255',
              'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}


def d1_tensor(image, preprocess):
    """Normalize a D1 image without any spatial resampling."""
    if preprocess != PREPROCESS:
        raise ValueError('D1 preprocessing must not resize or crop')
    if not isinstance(image, Image.Image) or image.mode != 'RGB' or image.size != (224, 224):
        raise ValueError('D1 input must be an RGB 224x224 image')
    pixels = np.array(image, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).float().div(255.0)
    mean = torch.tensor(PREPROCESS['mean']).view(1, 3, 1, 1)
    std = torch.tensor(PREPROCESS['std']).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    return tensor


def predict_d1(model, image, preprocess, *, synchronize=None):
    """Pass the exact D1 pixels, normalized channelwise, to PatchCore stages."""
    tensor = d1_tensor(image, preprocess)
    sync = synchronize or (lambda: None)
    sync(); started = time.perf_counter()
    stages = predict_stages(model, tensor)
    sync(); stages['model_seconds'] = time.perf_counter() - started
    return stages


def load_verified_weights(backbone, weights_path, expected_sha256):
    """Digest the exact bytes loaded into the backbone, with strict matching."""
    path = Path(weights_path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('weight file missing or symlink')
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected_sha256:
        raise ValueError('weight SHA256 mismatch')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    backbone.load_state_dict(state, strict=True)
    return actual


def run_patchcore_d1(category_dir, out, model, model_config, weights_path, expected_sha256, *, bank_dir, bank_identity, run_identity, synchronize=None, telemetry=None):
    """Use the controlled D1 loader and retain all PatchCore score stages."""
    from .d1_inference import run_d1
    if not isinstance(model_config, dict) or not model_config:
        raise ValueError('model configuration required')
    import faiss
    from patchcore.common import FaissNN
    faiss_mode = model_config.get('faiss')
    if (not isinstance(model.anomaly_scorer.nn_method, FaissNN)
        or faiss_mode not in ('cpu_IndexFlatL2', 'gpu_GpuIndexFlatL2')
        or model.anomaly_scorer.nn_method.on_gpu != (faiss_mode == 'gpu_GpuIndexFlatL2')
        or torch.device(model.device).type != ('cuda' if faiss_mode == 'gpu_GpuIndexFlatL2' else 'cpu')
        or model_config.get('faiss_version') != faiss.__version__
        or model_config.get('faiss_workers') != 1 or model_config.get('k') != model.anomaly_scorer.n_nearest_neighbours):
        raise ValueError('actual FAISS/device configuration mismatch')
    if Path(out).exists() or Path(out).is_symlink():
        raise FileExistsError('output must be new')
    weights_sha256 = load_verified_weights(model.backbone, weights_path, expected_sha256)
    from .m0_bank import load_bank
    from .portable_bank import bank_identity_for
    bank, metadata = load_bank(bank_dir, bank_identity)
    legacy_identity = {k: v for k, v in run_identity.items() if k != 'bank_sha256'}
    if bank_identity not in (bank_identity_for(run_identity), legacy_identity) or run_identity.get('bank_sha256') != metadata['bank_file_sha256']:
        raise ValueError('run and bank identity mismatch')
    if run_identity.get('weights_sha256') != weights_sha256 or run_identity.get('model_config') != model_config:
        raise ValueError('bank model or weights identity mismatch')
    model.anomaly_scorer.fit([bank])
    config = {'model': model_config, 'preprocess': PREPROCESS, 'weights_sha256': weights_sha256}
    config['run_identity'] = run_identity
    return run_d1(category_dir, out, 'm0_patchcore', config,
                  lambda image: predict_d1(model, image, PREPROCESS, synchronize=synchronize), synchronize=synchronize, telemetry=telemetry)
