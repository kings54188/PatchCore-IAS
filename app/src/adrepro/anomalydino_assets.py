"""Post-download verification for real AnomalyDINO DINOv2-S/14 assets.

This module does not download anything.  It returns a structured report and is
safe to call before the assets exist (status ``BLOCKED_ASSETS``).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

EXPECTED_COMMIT = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHT_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"
WEIGHT_BYTES = 88283115


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assets(repo: str | Path, dinov2_commit: str, weights: str | Path, weights_sha256: str) -> dict:
    repo, weights = Path(repo), Path(weights)
    report = {"schema": "anomalydino-real-asset-verification-v1",
              "expected_commit": EXPECTED_COMMIT, "expected_weight_url": WEIGHT_URL,
              "expected_weight_bytes": WEIGHT_BYTES,
              "download_performed": False, "model_executed": False,
              "status": "BLOCKED_ASSETS", "checks": {}, "errors": []}
    if not repo.is_dir() or not (repo / "hubconf.py").is_file():
        report["errors"].append("local DINOv2 repo with hubconf.py missing")
        return report
    if not weights.is_file() or weights.is_symlink():
        report["errors"].append("DINOv2 weights missing or symlinked")
        return report
    if len(weights_sha256) != 64 or any(c not in "0123456789abcdef" for c in weights_sha256):
        report["errors"].append("full lowercase weights SHA256 required")
        return report
    try:
        actual_commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=all"], text=True).strip()
    except Exception as exc:
        report["errors"].append(f"repo git identity failed: {exc}")
        return report
    report["checks"].update({"repo": str(repo), "repo_commit": actual_commit,
                             "repo_clean": not dirty,
                             "weights": str(weights), "weights_bytes": weights.stat().st_size,
                             "weights_sha256": _sha(weights)})
    if actual_commit != dinov2_commit or dinov2_commit != EXPECTED_COMMIT:
        report["errors"].append("DINOv2 repo commit mismatch")
    if dirty:
        report["errors"].append("DINOv2 repo is dirty")
    if weights.stat().st_size != WEIGHT_BYTES:
        report["errors"].append("DINOv2 weight file size mismatch")
    if _sha(weights) != weights_sha256:
        report["errors"].append("DINOv2 weight SHA256 mismatch")
    if report["errors"]:
        return report
    try:
        from .anomalydino_offline import extract_tokens, prepare_image
        from .anomalydino_core import ExactCosineIndex, augment_reference
        from .anomalydino_runner import load_local_dinov2
        model = load_local_dinov2(repo, weights, weights_sha256, device="cpu")
        report["model_executed"] = True
        image = Image.fromarray(np.zeros((224, 224, 3), dtype=np.uint8))
        tensor, geo = prepare_image(image, "d1")
        tokens, meta = extract_tokens(model, image, "d1")
        rotated = augment_reference(image, (0, 45, 90, 135, 180, 225, 270, 315))
        rotation_shapes = [list(prepare_image(Image.fromarray(item), "d1")[0].shape) for item in rotated]
        index = ExactCosineIndex(tokens, backend="numpy")
        distances, _ = index.search(tokens, 1)
        report["checks"].update({
            "input_shape": list(tensor.shape), "grid_hw": list(meta["grid_hw"]),
            "token_shape": list(tokens.shape), "feature_dim": int(tokens.shape[1]),
            "tokens_finite": bool(np.isfinite(tokens).all()),
            "norm_min": float(np.linalg.norm(tokens, axis=1).min()),
            "norm_max": float(np.linalg.norm(tokens, axis=1).max()),
            "rotation_count": len(rotated), "rotation_shapes": rotation_shapes,
            "self_distance_max": float(distances.max()),
            "faiss_backend": "cpu",
            "top1p_self_score": float(np.sort(distances[:, 0])[-max(1, int(len(distances) * .01)):].mean()),
        })
        if tokens.shape[1] != 384 or tokens.shape[0] != 1024:
            raise ValueError("token shape is not (1024, 384)")
        if not np.isfinite(tokens).all() or distances.max() > 1e-5 or len(rotated) != 8:
            raise ValueError("token/rotation/self-match check failed")
        report["status"] = "ANOMALYDINO_REAL_ASSET_VERIFIED"
    except Exception as exc:
        report["errors"].append(f"real model load/checks failed: {exc}")
    return report
