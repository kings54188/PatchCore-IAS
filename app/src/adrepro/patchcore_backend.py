"""Explicit PatchCore CPU/GPU backend selection; never silently fall back."""
from __future__ import annotations


def validate_backend(backend, gpu_authorized, torch_module, faiss_module):
    if backend not in ('cpu', 'gpu'): raise ValueError('backend must be cpu or gpu')
    if backend == 'cpu':
        if gpu_authorized: raise ValueError('GPU authorization flag conflicts with CPU backend')
        return {'device': 'cpu', 'faiss': 'cpu_IndexFlatL2'}
    if not gpu_authorized: raise ValueError('GPU backend requires explicit future execution authorization')
    if not hasattr(faiss_module, 'StandardGpuResources') or not hasattr(faiss_module, 'GpuIndexFlatL2'):
        raise RuntimeError('FAISS GPU unavailable; refusing CPU fallback')
    if not torch_module.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU fallback')
    return {'device': 'cuda:0', 'faiss': 'gpu_GpuIndexFlatL2'}
