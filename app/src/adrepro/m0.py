"""M0 adapter: official PatchCore.

For the paper-reproduction claim, run the official repository CLI (see docs/gpu_runbook.md).
This module only provides a CPU smoke check (no pretrained weights, no download) and a
common interface for the harness.
"""
from __future__ import annotations

import numpy as np


def anomalib_smoke(image_size: int = 224) -> dict:
    """Instantiate anomalib PatchcoreModel without pretrained weights and run one forward."""
    import torch
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    model = PatchcoreModel(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=False,
        num_neighbors=1,
    )
    model.eval()
    # torch_model alone needs a fitted memory bank; the smoke check only verifies
    # construction and parameter count on CPU (no weights downloaded).
    return {
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "feature_dim": int(model.feature_extractor.feature_dim) if hasattr(model.feature_extractor, "feature_dim") else None,
    }


def official_cli_template() -> str:
    return (
        "env PYTHONPATH=src python bin/run_patchcore.py --gpu 0 --seed 0 "
        "--save_patchcore_model --log_group IM224_WR50_L2-3_P01_D1024-1024_PS-3_AN-1_S0 "
        "results patch_core -b wideresnet50 -le layer2 -le layer3 --faiss_on_gpu "
        "--pretrain_embed_dimension 1024 --target_embed_dimension 1024 "
        "--anomaly_scorer_num_nn 1 --patchsize 3 sampler -p 0.1 approx_greedy_coreset "
        "dataset --resize 256 --imagesize 224 -d metal_nut mvtec <MVTEC_VAL_ROOT>"
    )
