"""Model pipelines M0/M1/M2.

M0: official PatchCore (adapter; GPU/CPU via anomalib or official repo).
M1: PC-DINO -- a DINOv2 token nearest-neighbour method (not a strict ablation).
M2: synthetic approximation for tests, not the official pipeline.

All heavy backbones are injected via `feature_fn` so the logic is unit-testable on CPU
with synthetic tensors and no model downloads.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

Tokens = np.ndarray  # (N, D)
FeatureFn = Callable[[np.ndarray], tuple[Tokens, tuple[int, int]]]


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def greedy_coreset(tokens: np.ndarray, ratio: float, seed: int = 0) -> np.ndarray:
    """Farthest-point (k-center) coreset. Deterministic given seed."""
    x = l2_normalize(tokens)
    n = x.shape[0]
    k = max(1, int(n * ratio))
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(0, n))]
    dist = np.linalg.norm(x - x[chosen[0]], axis=1)
    for _ in range(k - 1):
        idx = int(np.argmax(dist))
        chosen.append(idx)
        dist = np.minimum(dist, np.linalg.norm(x - x[idx], axis=1))
    return np.array(sorted(set(chosen)))


def knn_distance(query: np.ndarray, bank: np.ndarray, k: int = 1) -> np.ndarray:
    """Cosine distance (1 - cos) to the k nearest bank vectors, averaged over k."""
    q = l2_normalize(query)
    b = l2_normalize(bank)
    sim = q @ b.T
    k = min(k, b.shape[0])
    # top-k similarities
    idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    vals = np.take_along_axis(sim, idx, axis=1)
    return (1.0 - vals).mean(axis=1)


def pca_foreground_mask(tokens: np.ndarray, grid: tuple[int, int], threshold: float = 10.0, border: float = 0.2) -> np.ndarray:
    """DINOv2 PCA first-component mask, as in the official AnomalyDINO code."""
    from sklearn.decomposition import PCA
    import cv2

    x = np.asarray(tokens, dtype=np.float32)
    first = PCA(n_components=1, svd_solver="randomized", random_state=0).fit_transform(x)[:, 0]
    mask = (first > threshold).reshape(grid)
    h, w = grid
    m = mask[int(h * border): int(h * (1 - border)), int(w * border): int(w * (1 - border))]
    if m.sum() <= m.size * 0.35:
        mask = (-first > threshold).reshape(grid)
    k = np.ones((3, 3), np.uint8)
    mask = cv2.dilate(mask.astype(np.uint8), k).astype(bool)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    if mask.sum() == 0:
        # safety fallback: an all-background mask would make scoring undefined
        mask = np.ones(grid, dtype=bool)
    return mask.ravel()


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    import cv2

    center = tuple(np.array(image.shape[1::-1]) / 2)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)


@dataclass
class Bank:
    tokens: np.ndarray
    grid: tuple[int, int]
    meta: dict = field(default_factory=dict)


class PCDinoPipeline:
    """M1: DINOv2 (or other) token nearest-neighbour pipeline."""

    def __init__(self, feature_fn: FeatureFn, coreset_ratio: float = 0.0, k: int = 1, aggregation: str = "max", seed: int = 0):
        self.feature_fn = feature_fn
        self.coreset_ratio = coreset_ratio
        self.k = k
        self.aggregation = aggregation
        self.seed = seed
        self.bank: Bank | None = None

    def build(self, ref_images: Sequence[np.ndarray]) -> Bank:
        all_tokens = []
        meta = []
        for img in ref_images:
            tok, grid = self.feature_fn(img)
            all_tokens.append(tok)
            meta.append({"grid": grid, "n": int(tok.shape[0])})
        tokens = np.concatenate(all_tokens, axis=0)
        if self.coreset_ratio and 0 < self.coreset_ratio < 1:
            idx = greedy_coreset(tokens, self.coreset_ratio, self.seed)
            tokens = tokens[idx]
        self.bank = Bank(tokens=tokens, grid=meta[0]["grid"], meta={"refs": len(ref_images), "bank": int(tokens.shape[0])})
        return self.bank

    def score(self, image: np.ndarray) -> tuple[float, np.ndarray]:
        if self.bank is None:
            raise RuntimeError("build() first")
        tok, grid = self.feature_fn(image)
        dist = knn_distance(tok, self.bank.tokens, self.k)
        if self.aggregation == "max":
            score = float(dist.max())
        elif self.aggregation == "meantop1p":
            from .metrics import mean_top1p
            score = mean_top1p(dist)
        else:
            raise ValueError(self.aggregation)
        return score, dist.reshape(grid)


class AnomalyDinoPipeline(PCDinoPipeline):
    """Synthetic approximation; the official implementation differs."""

    def __init__(self, feature_fn: FeatureFn, mask: bool = True, rotation: bool = True, angles: Sequence[float] = (0, 45, 90, 135, 180, 225, 270, 315), **kw):
        super().__init__(feature_fn, aggregation="meantop1p", **kw)
        self.mask = mask
        self.rotation = rotation
        self.angles = tuple(angles)

    def build(self, ref_images: Sequence[np.ndarray]) -> Bank:
        all_tokens = []
        for img in ref_images:
            variants = [rotate_image(img, a) for a in self.angles] if self.rotation else [img]
            for v in variants:
                tok, grid = self.feature_fn(v)
                all_tokens.append(tok)
        tokens = np.concatenate(all_tokens, axis=0)
        self.bank = Bank(tokens=tokens, grid=grid, meta={"refs": len(ref_images), "bank": int(tokens.shape[0])})
        return self.bank

    def score(self, image: np.ndarray) -> tuple[float, np.ndarray]:
        if self.bank is None:
            raise RuntimeError("build() first")
        tok, grid = self.feature_fn(image)
        mask = pca_foreground_mask(tok, grid) if self.mask else np.ones(tok.shape[0], dtype=bool)
        dist = knn_distance(tok[mask], self.bank.tokens, self.k)
        out = np.zeros(tok.shape[0], dtype=float)
        out[mask] = dist
        score = float(np.mean(np.sort(dist)[-max(1, int(dist.size * 0.01)):]))
        return score, out.reshape(grid)
