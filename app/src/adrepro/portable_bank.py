"""Backend-independent identity of a frozen PatchCore reference bank."""
from __future__ import annotations

# These fields describe execution, not which reference embeddings are stored.
_RUNTIME_KEYS = {'backend', 'faiss', 'faiss_version', 'faiss_workers', 'torch_version',
                 'torchvision_version', 'numpy_version', 'pillow_version'}


def bank_identity_for(run_identity):
    if not isinstance(run_identity, dict) or not isinstance(run_identity.get('model_config'), dict):
        raise ValueError('run identity and model configuration required')
    identity = dict(run_identity)
    identity.pop('bank_sha256', None)
    identity['model_config'] = {k: v for k, v in run_identity['model_config'].items() if k not in _RUNTIME_KEYS}
    return identity


def load_compatible_bank(path, run_identity):
    """Read either the new portable identity or the exact prior run identity."""
    import json
    from pathlib import Path
    from .m0_bank import load_bank
    path = Path(path)
    meta_path = path / 'bank.json'
    if path.is_symlink() or meta_path.is_symlink() or not meta_path.is_file():
        raise ValueError('invalid bank metadata')
    metadata = json.loads(meta_path.read_bytes())
    portable = bank_identity_for(run_identity)
    legacy = {k: v for k, v in run_identity.items() if k != 'bank_sha256'}
    actual = metadata.get('identity')
    if actual == portable:
        chosen, kind = portable, 'portable'
    elif actual == legacy:
        chosen, kind = legacy, 'legacy-exact'
    else:
        raise ValueError('bank identity mismatch')
    bank, checked = load_bank(path, chosen)
    return bank, checked, kind
