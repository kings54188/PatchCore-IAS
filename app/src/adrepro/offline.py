"""Explicit, hash-checked offline DINOv2 loading."""
import hashlib
from pathlib import Path


def checked_weights(repo, weights, sha256):
    repo, weights = Path(repo).resolve(), Path(weights).resolve()
    if not (repo / 'hubconf.py').is_file():
        raise ValueError('local DINOv2 repository with hubconf.py required')
    if len(sha256) != 64 or any(c not in '0123456789abcdef' for c in sha256):
        raise ValueError('explicit lowercase SHA256 required')
    h = hashlib.sha256()
    with weights.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    if h.hexdigest() != sha256:
        raise ValueError('weight SHA256 mismatch')
    return repo, weights


def load_dino(repo, weights, sha256, name):
    import torch
    repo, weights = checked_weights(repo, weights, sha256)
    model = torch.hub.load(str(repo), name, source='local', pretrained=False)
    state = torch.load(weights, map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    return model
