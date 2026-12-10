"""Independent, model-agnostic CPU reference implementation of AnomalyDINO.

This module is a *scoring* prototype, not a DINOv2 model.  It intentionally has
no dependency on torch, PatchCore, the local AnomalyDINO checkout, or the
network.  A caller supplies patch tokens through ``extract``; the only shipped
backend is ``SyntheticPatchEncoder``, which is deterministic but is explicitly
marked as synthetic in every result.  Do not read its numbers as model quality.

Semantics mirrored from upstream commit
``b9d1c2648e3a5247437d4d953d907a8f3d994457``:

* shorter edge -> 448 (bicubic, PIL/torchvision path), right/bottom crop to a
  multiple of 14 (``src/backbones.py:110-122``);
* ImageNet normalization (``src/backbones.py:102-106``);
* last-block patch tokens, no CLS token (``src/backbones.py:125-133``);
* optional 8 rotations at 45 degree steps (``src/utils.py:7-22``);
* optional PCA-first-component background mask (``src/backbones.py:159-174``);
* 1-NN with L2-normalized vectors, cosine distance = squared-L2 / 2
  (``src/detection.py:122-124,167-178``);
* image score = mean of the top 1% of patch distances, with max fallback when
  ``int(n * 0.01) == 0`` (``src/post_eval.py:293-300``);
* bilinear upsample to original size + Gaussian sigma 4 (``src/utils.py:25-30``).

Known deliberate deviations are recorded in ``Geometry.mode`` and in
``aggregate_image_score`` (``upstream_zero_fill`` vs ``foreground_only``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA

PATCH_SIZE = 14
RESOLUTION = 448
ROTATION_ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
IMAGENET_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
SYNTHETIC_BACKEND = "synthetic_deterministic_patch_stats_v1"


def _rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image, Image.Image):
        if image.mode != "RGB":
            image = image.convert("RGB")
        array = np.asarray(image)
    else:
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError("RGB HxWx3 image required")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


@dataclass(frozen=True)
class Geometry:
    """Geometry of one prepared image.

    ``original_wh`` is the PIL size.  ``resized_wh`` is after shorter-edge
    resize.  ``observed_wh`` is the part of the resized image actually fed to
    the ViT (upstream crop) or padded input region (pad_full).
    """

    mode: str
    original_wh: tuple[int, int]
    resized_wh: tuple[int, int]
    observed_wh: tuple[int, int]
    prepared_wh: tuple[int, int]
    grid_hw: tuple[int, int]
    crop_xywh: tuple[int, int, int, int]
    padding_right_bottom: tuple[int, int]

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "original_wh": list(self.original_wh),
            "resized_wh": list(self.resized_wh),
            "observed_wh": list(self.observed_wh),
            "prepared_wh": list(self.prepared_wh),
            "grid_hw": list(self.grid_hw),
            "crop_xywh": list(self.crop_xywh),
            "padding_right_bottom": list(self.padding_right_bottom),
            "patch_size": PATCH_SIZE,
            "shorter_edge": RESOLUTION,
        }


def prepare_image(
    image: Image.Image | np.ndarray,
    *,
    mode: str = "upstream_crop",
    shorter_edge: int = RESOLUTION,
    patch_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, Geometry]:
    """Return normalized CHW float32 and geometry, matching upstream preprocessing.

    ``mode='upstream_crop'`` crops the right/bottom edge to a multiple of the
    patch size.  ``mode='pad_full'`` replicates the right/bottom edge instead;
    that variant preserves the complete resized image but is *not* upstream.
    """
    if mode not in ("upstream_crop", "pad_full"):
        raise ValueError("mode must be upstream_crop or pad_full")
    rgb = _rgb_array(image)
    height, width = rgb.shape[:2]
    if min(height, width) <= 0:
        raise ValueError("invalid image size")
    if width <= height:
        resized_w, resized_h = shorter_edge, int(shorter_edge * height / width)
    else:
        resized_h, resized_w = shorter_edge, int(shorter_edge * width / height)
    pil = Image.fromarray(rgb).resize((resized_w, resized_h), Image.Resampling.BICUBIC)
    array = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
    array = (array - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]

    if mode == "upstream_crop":
        observed_w = resized_w - resized_w % patch_size
        observed_h = resized_h - resized_h % patch_size
        if observed_w <= 0 or observed_h <= 0:
            raise ValueError("image smaller than one patch after resize")
        array = array[:, :observed_h, :observed_w]
        prepared_h, prepared_w = observed_h, observed_w
        crop = (0, 0, observed_w, observed_h)
        padding = (0, 0)
    else:
        observed_w, observed_h = resized_w, resized_h
        pad_right = (-resized_w) % patch_size
        pad_bottom = (-resized_h) % patch_size
        array = np.pad(
            array,
            ((0, 0), (0, pad_bottom), (0, pad_right)),
            mode="edge",
        )
        prepared_h, prepared_w = resized_h + pad_bottom, resized_w + pad_right
        crop = (0, 0, resized_w, resized_h)
        padding = (pad_right, pad_bottom)

    if prepared_h % patch_size or prepared_w % patch_size:
        raise ValueError("prepared geometry is not patch aligned")
    geometry = Geometry(
        mode=mode,
        original_wh=(width, height),
        resized_wh=(resized_w, resized_h),
        observed_wh=(observed_w, observed_h),
        prepared_wh=(prepared_w, prepared_h),
        grid_hw=(prepared_h // patch_size, prepared_w // patch_size),
        crop_xywh=crop,
        padding_right_bottom=padding,
    )
    return np.ascontiguousarray(array, dtype=np.float32), geometry


def rotate_image(image: Image.Image | np.ndarray, angle: float) -> np.ndarray:
    """Rotate an RGB uint8 image exactly like upstream ``src/utils.py:18-22``."""
    import cv2

    rgb = _rgb_array(image)
    if angle == 0:
        return rgb.copy()
    center = (rgb.shape[1] / 2.0, rgb.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    return cv2.warpAffine(
        rgb,
        matrix,
        (rgb.shape[1], rgb.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_DEFAULT,
    )


def augment_reference(
    image: Image.Image | np.ndarray,
    angles: Sequence[float] = ROTATION_ANGLES,
) -> list[np.ndarray]:
    """Return one rotated copy per angle, including the original at 0 degrees."""
    return [rotate_image(image, angle) for angle in angles]


def validate_tokens(tokens: np.ndarray, grid_hw: Sequence[int], *, feature_dim: int | None = None) -> np.ndarray:
    """Return contiguous float32 (patches, dim) and reject malformed/non-finite input."""
    array = np.asarray(tokens, dtype=np.float32)
    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError("patch tokens must be (n_patches, dim)")
    expected = int(grid_hw[0]) * int(grid_hw[1])
    if array.shape[0] != expected:
        raise ValueError(f"token count {array.shape[0]} != grid product {expected}")
    if feature_dim is not None and array.shape[1] != feature_dim:
        raise ValueError("feature dimension mismatch")
    if not np.isfinite(array).all():
        raise ValueError("non-finite patch token")
    norms = np.linalg.norm(array, axis=1)
    if (norms <= 1e-12).any():
        raise ValueError("zero-norm patch token cannot be normalized")
    return np.ascontiguousarray(array, dtype=np.float32)


def pca_foreground_mask(
    tokens: np.ndarray,
    grid_hw: Sequence[int],
    *,
    threshold: float = 10.0,
    masking_type: bool | None = True,
    border: float = 0.2,
    kernel_size: int = 3,
    random_state: int = 0,
) -> np.ndarray:
    """PCA-first-component foreground mask, mirrored from upstream.

    Upstream uses ``PCA(n_components=1, svd_solver='randomized')`` and has no
    fixed random state.  ``random_state`` is fixed here for reproducibility;
    the sign ambiguity is resolved by the same centre-crop rule as upstream.
    """
    tokens = np.asarray(tokens, dtype=np.float32)
    if tokens.ndim != 2:
        raise ValueError("tokens must be 2-D")
    n = tokens.shape[0]
    if not masking_type:
        return np.ones(n, dtype=bool)
    if n < 2:
        return np.ones(n, dtype=bool)
    pca = PCA(n_components=1, svd_solver="randomized", random_state=random_state)
    first_pc = pca.fit_transform(tokens).reshape(-1)
    mask = first_pc > threshold
    rows, cols = int(grid_hw[0]), int(grid_hw[1])
    if rows * cols != n:
        raise ValueError("grid does not match token count")
    grid = mask.reshape(rows, cols)
    r0, r1 = int(rows * border), int(rows * (1 - border))
    c0, c1 = int(cols * border), int(cols * (1 - border))
    centre = grid[r0:r1, c0:c1]
    if centre.sum() <= centre.size * 0.35:
        mask = -first_pc > threshold
    import cv2

    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask_u8 = mask.astype(np.uint8)
    mask_u8 = cv2.dilate(mask_u8, kernel)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)
    result = mask_u8.astype(bool).reshape(-1)
    if not result.any():
        raise ValueError("PCA foreground mask removed every patch")
    return result


def mean_top1p(values: np.ndarray) -> float:
    """Exact upstream ``mean_top1p``: top ``int(n*0.01)`` mean, max if that is 0."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        raise ValueError("cannot aggregate an empty distance set")
    if not np.isfinite(flat).all():
        raise ValueError("non-finite patch distance")
    count = int(flat.size * 0.01)
    if count == 0:
        return float(np.max(flat))
    return float(np.sort(flat)[-count:].mean())


def aggregate_image_score(
    selected_distances: np.ndarray,
    mask: np.ndarray | None,
    *,
    mode: str = "upstream_zero_fill",
) -> float:
    """Image score from distances of selected (foreground) patches.

    Upstream first writes selected distances into a zero vector of *all*
    patches and then calls ``mean_top1p`` on that vector
    (``src/detection.py:180-188``).  ``upstream_zero_fill`` reproduces that,
    including its top-1% count denominator.  ``foreground_only`` is provided
    only to expose the difference; it is not the upstream score.
    """
    selected = np.asarray(selected_distances, dtype=np.float64).reshape(-1)
    if mask is None:
        return mean_top1p(selected)
    mask = np.asarray(mask, dtype=bool).reshape(-1)
    if selected.size != int(mask.sum()):
        raise ValueError("selected distance count does not match mask")
    if mode == "foreground_only":
        return mean_top1p(selected)
    if mode != "upstream_zero_fill":
        raise ValueError("unknown aggregation mode")
    filled = np.zeros(mask.size, dtype=np.float64)
    filled[mask] = selected
    return mean_top1p(filled)


def _unit_rows(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array, dtype=np.float32)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("zero norm vector")
    return np.ascontiguousarray(array / norms, dtype=np.float32)


class ExactCosineIndex:
    """Exact 1-NN/k-NN cosine index with an optional real FAISS backend.

    Unit-normalized vectors are indexed with ``IndexFlatL2`` and the returned
    squared L2 is divided by two, which equals ``1 - cosine``.  The numpy
    backend computes the same quantity directly and is the CPU fallback.
    """

    def __init__(self, bank: np.ndarray, *, backend: str = "numpy"):
        if backend not in ("numpy", "faiss"):
            raise ValueError("backend must be numpy or faiss")
        bank = np.asarray(bank, dtype=np.float32)
        if bank.ndim != 2 or bank.shape[0] == 0:
            raise ValueError("bank must be a non-empty 2-D matrix")
        if not np.isfinite(bank).all():
            raise ValueError("non-finite bank feature")
        self.bank_unit = _unit_rows(bank)
        self.backend = backend
        self._index = None
        if backend == "faiss":
            import faiss

            self._faiss = faiss
            self._index = faiss.IndexFlatL2(self.bank_unit.shape[1])
            self._index.add(self.bank_unit)

    def search(self, query: np.ndarray, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
        query = np.asarray(query, dtype=np.float32)
        if query.ndim != 2 or query.shape[1] != self.bank_unit.shape[1]:
            raise ValueError("query dimension mismatch")
        if not np.isfinite(query).all():
            raise ValueError("non-finite query feature")
        if not 1 <= k <= self.bank_unit.shape[0]:
            raise ValueError("k outside bank size")
        query_unit = _unit_rows(query)
        if self.backend == "faiss":
            squared, indices = self._index.search(query_unit, int(k))
            return np.asarray(squared, dtype=np.float64) / 2.0, np.asarray(indices, dtype=np.int64)
        similarities = query_unit @ self.bank_unit.T
        if k == 1:
            indices = np.argmax(similarities, axis=1)[:, None]
        else:
            candidates = np.argpartition(-similarities, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(similarities, candidates, axis=1), axis=1)
            indices = np.take_along_axis(candidates, order, axis=1)
        best = np.take_along_axis(similarities, indices, axis=1)
        return np.asarray(1.0 - best, dtype=np.float64), np.asarray(indices, dtype=np.int64)


class SyntheticPatchEncoder:
    """Deterministic synthetic patch-token backend (never a DINOv2 model).

    Features are a fixed trigonometric projection of per-patch channel
    statistics.  They are sufficient to exercise shapes, finite-value checks,
    identity/self-match behaviour and nearest-neighbour retrieval.  They say
    nothing about DINOv2 feature quality or anomaly-detection performance.
    """

    backend = SYNTHETIC_BACKEND
    real_model = False
    feature_dim = 384
    patch_size = PATCH_SIZE

    def extract(self, chw: np.ndarray) -> np.ndarray:
        array = np.asarray(chw, dtype=np.float32)
        if array.ndim != 3 or array.shape[0] != 3:
            raise ValueError("CHW image required")
        _, height, width = array.shape
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("image is not patch aligned")
        rows = height // self.patch_size
        cols = width // self.patch_size
        patches = array.reshape(3, rows, self.patch_size, cols, self.patch_size)
        patches = patches.transpose(1, 3, 0, 2, 4).reshape(rows * cols, -1)
        mean = patches.mean(axis=1)
        std = patches.std(axis=1)
        minimum = patches.min(axis=1)
        maximum = patches.max(axis=1)
        index = np.arange(rows * cols, dtype=np.float32)[:, None]
        dim = np.arange(self.feature_dim, dtype=np.float32)[None, :]
        phase = (index + 1.0) * (dim + 1.0) * 0.017
        tokens = (
            np.sin(phase) * (mean[:, None] + 0.25)
            + np.cos(phase * 1.37) * (std[:, None] + 0.125)
            + np.sin(phase * 0.41 + 1.0) * (minimum[:, None] - maximum[:, None])
        )
        tokens = np.ascontiguousarray(tokens, dtype=np.float32)
        return validate_tokens(tokens, (rows, cols), feature_dim=self.feature_dim)


@dataclass
class ReferenceBank:
    features: np.ndarray
    index: ExactCosineIndex
    metadata: dict


def build_reference_bank(
    encoder,
    images: Iterable[Image.Image | np.ndarray],
    *,
    rotation: bool = False,
    angles: Sequence[float] = ROTATION_ANGLES,
    masking: bool = False,
    mask_reference_images: bool = False,
    threshold: float = 10.0,
    index_backend: str = "numpy",
    seed: int = 0,
) -> ReferenceBank:
    """Build the nominal patch bank without coreset subsampling.

    Upstream appends all (optionally rotated) reference patches.  Reference
    masking is off by default upstream (``--mask_ref_images`` default False),
    so ``mask_reference_images`` defaults to False here as well.
    """
    images = list(images)
    if not images:
        raise ValueError("at least one reference image is required")
    parts: list[np.ndarray] = []
    per_image: list[dict] = []
    feature_dim: int | None = None
    for image_index, image in enumerate(images):
        variants = augment_reference(image, angles) if rotation else [_rgb_array(image)]
        variant_counts = []
        for angle, variant in zip(angles if rotation else (0,), variants):
            tensor, geometry = prepare_image(variant)
            tokens = validate_tokens(encoder.extract(tensor), geometry.grid_hw)
            if feature_dim is None:
                feature_dim = tokens.shape[1]
            elif tokens.shape[1] != feature_dim:
                raise ValueError("inconsistent feature dimension")
            if masking and mask_reference_images:
                mask = pca_foreground_mask(tokens, geometry.grid_hw, threshold=threshold, random_state=seed)
            else:
                mask = np.ones(tokens.shape[0], dtype=bool)
            selected = tokens[mask]
            if selected.shape[0] == 0:
                raise ValueError("reference mask selected no patches")
            parts.append(selected)
            variant_counts.append({"angle": float(angle), "patches": int(selected.shape[0])})
        per_image.append(
            {
                "reference_index": image_index,
                "original_wh": list(geometry.original_wh),
                "grid_hw": list(geometry.grid_hw),
                "variants": variant_counts,
            }
        )
    features = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)
    metadata = {
        "backend": getattr(encoder, "backend", type(encoder).__name__),
        "real_model": bool(getattr(encoder, "real_model", False)),
        "feature_dim": int(features.shape[1]),
        "bank_patches": int(features.shape[0]),
        "references": len(images),
        "rotation": bool(rotation),
        "angles": [float(a) for a in (angles if rotation else (0,))],
        "masking": bool(masking),
        "mask_reference_images": bool(mask_reference_images),
        "threshold": float(threshold),
        "coreset": False,
        "per_image": per_image,
    }
    return ReferenceBank(features=features, index=ExactCosineIndex(features, backend=index_backend), metadata=metadata)


def anomaly_map_from_grid(
    patch_distances: np.ndarray,
    geometry: Geometry,
    *,
    sigma: float = 4.0,
) -> np.ndarray:
    """Upsample the patch grid and smooth it, mirroring ``dists2map``.

    For ``upstream_crop`` the grid is resized straight to the *original* image
    size, exactly like upstream; the dropped right/bottom strip is therefore
    stretched rather than mapped.  For ``pad_full`` the padded grid is cropped
    back to the observed region first.
    """
    import cv2

    grid = np.asarray(patch_distances, dtype=np.float32)
    if grid.shape != tuple(geometry.grid_hw):
        raise ValueError("grid shape mismatch")
    if geometry.mode == "upstream_crop":
        resized = cv2.resize(grid, geometry.original_wh, interpolation=cv2.INTER_LINEAR)
    elif geometry.mode == "pad_full":
        padded = cv2.resize(grid, geometry.prepared_wh, interpolation=cv2.INTER_LINEAR)
        observed = padded[: geometry.observed_wh[1], : geometry.observed_wh[0]]
        resized = cv2.resize(observed, geometry.original_wh, interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError("unknown geometry mode")
    smoothed = gaussian_filter(resized, sigma=sigma)
    if not np.isfinite(smoothed).all():
        raise ValueError("non-finite anomaly map")
    return np.asarray(smoothed, dtype=np.float32)


def predict(
    encoder,
    bank: ReferenceBank,
    image: Image.Image | np.ndarray,
    *,
    mode: str = "upstream_crop",
    masking: bool = False,
    threshold: float = 10.0,
    k: int = 1,
    seed: int = 0,
) -> dict:
    """Score one image with 1-NN (or k-NN mean) cosine distance.

    Returns patch grid distances, selected foreground distances, the image
    score, the smoothed full-resolution map, nearest-neighbour indices and
    geometry.  The score uses the upstream zero-filled top-1% aggregation.
    """
    if getattr(encoder, "backend", None) != bank.metadata["backend"]:
        raise ValueError("encoder/bank backend mismatch")
    tensor, geometry = prepare_image(image, mode=mode)
    tokens = validate_tokens(encoder.extract(tensor), geometry.grid_hw, feature_dim=bank.metadata["feature_dim"])
    if masking:
        mask = pca_foreground_mask(tokens, geometry.grid_hw, threshold=threshold, random_state=seed)
    else:
        mask = np.ones(tokens.shape[0], dtype=bool)
    selected = tokens[mask]
    distances, neighbours = bank.index.search(selected, k=k)
    if k > 1:
        selected_distances = distances.mean(axis=1)
    else:
        selected_distances = distances[:, 0]
    score = aggregate_image_score(selected_distances, mask, mode="upstream_zero_fill")
    full = np.zeros(mask.size, dtype=np.float32)
    full[mask] = selected_distances.astype(np.float32)
    grid = full.reshape(geometry.grid_hw)
    map_array = anomaly_map_from_grid(grid, geometry)
    if not np.isfinite(score) or not np.isfinite(map_array).all():
        raise ValueError("non-finite anomaly result")
    return {
        "score": float(score),
        "score_definition": "mean top 1% patch cosine distances; max if int(n*0.01)==0",
        "aggregation": "upstream_zero_fill",
        "k": int(k),
        "metric": "L2_normalized/2 (1 - cosine)",
        "mask_applied": bool(masking),
        "mask_patches": int(mask.sum()),
        "total_patches": int(mask.size),
        "patch_distances": grid,
        "selected_distances": selected_distances,
        "map": map_array,
        "neighbours": neighbours,
        "geometry": geometry.as_dict(),
        "bank_backend": bank.metadata["backend"],
        "bank_patches": bank.metadata["bank_patches"],
    }


def self_identity_check(
    encoder,
    image: Image.Image | np.ndarray,
    *,
    mode: str = "upstream_crop",
    index_backend: str = "numpy",
) -> dict:
    """Check that a query identical to the only reference has distance ~0.

    This is a leakage/self-match sanity check for the *implementation*.  It is
    not evidence of real-model duplicate handling.
    """
    bank = build_reference_bank(encoder, [image], rotation=False, index_backend=index_backend)
    result = predict(encoder, bank, image, mode=mode, masking=False)
    self_distance = float(np.max(result["selected_distances"]))
    return {
        "score": result["score"],
        "max_patch_distance_to_same_reference": self_distance,
        "self_match_within_1e-6": bool(self_distance <= 1e-6),
        "bank_patches": bank.metadata["bank_patches"],
    }


__all__ = [
    "PATCH_SIZE",
    "RESOLUTION",
    "ROTATION_ANGLES",
    "SYNTHETIC_BACKEND",
    "Geometry",
    "prepare_image",
    "rotate_image",
    "augment_reference",
    "validate_tokens",
    "pca_foreground_mask",
    "mean_top1p",
    "aggregate_image_score",
    "ExactCosineIndex",
    "SyntheticPatchEncoder",
    "ReferenceBank",
    "build_reference_bank",
    "anomaly_map_from_grid",
    "predict",
    "self_identity_check",
]
