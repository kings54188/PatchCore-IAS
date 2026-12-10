"""Evaluation metrics matching the official protocols.

Image: AUROC / AP / max-F1 (F1 is auxiliary; no threshold fitting on test).
Pixel: AUROC / AP / max-F1 on flattened pixels.
Localization: AU-PRO with FPR limit 0.3 (MVTec/PatchCore/AnomalyDINO convention).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

STRUCT = np.ones((3, 3), dtype=int)


def _f1_max(y_true: np.ndarray, scores: np.ndarray) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    finite = np.isfinite(f1)
    return float(np.max(f1[finite])) if finite.any() else 0.0


def image_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels).astype(int).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    if labels.size != scores.size:
        raise ValueError("labels/scores size mismatch")
    if labels.min() == labels.max():
        return {"auroc": float("nan"), "ap": float("nan"), "f1_max": float("nan")}
    return {
        "auroc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
        "f1_max": _f1_max(labels, scores),
    }


def pixel_metrics(maps: list[np.ndarray], gts: list[np.ndarray]) -> dict[str, float]:
    if len(maps) != len(gts):
        raise ValueError("maps/gts size mismatch")
    pred = np.concatenate([np.asarray(m, dtype=float).ravel() for m in maps])
    gt = np.concatenate([np.asarray(g, dtype=float).ravel() for g in gts])
    gt = (gt > 0).astype(int)
    if gt.min() == gt.max():
        return {"auroc": float("nan"), "ap": float("nan"), "f1_max": float("nan")}
    return {
        "auroc": float(roc_auc_score(gt, pred)),
        "ap": float(average_precision_score(gt, pred)),
        "f1_max": _f1_max(gt, pred),
    }


def mean_top1p(distances: np.ndarray) -> float:
    """Official AnomalyDINO image score: mean of the top 1% patch distances."""
    d = np.asarray(distances, dtype=float).ravel()
    k = int(d.size * 0.01)
    if k == 0:
        return float(np.max(d))
    return float(np.mean(np.sort(d)[-k:]))


def pro_curve(maps: list[np.ndarray], gts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Exact PRO curve, matching the MVTec / AnomalyDINO reference implementation.

    Each GT connected region contributes 1/region_size per predicted-positive pixel,
    so a region is only fully credited when all its pixels are detected. The curve is
    appended with (0,0) and (1,1), and tied scores keep only the last point.
    """
    maps = [np.asarray(m, dtype=float) for m in maps]
    gts = [(np.asarray(g) > 0).astype(int) for g in gts]
    if not maps:
        raise ValueError("empty maps")
    scores, fp_w, pro_w = [], [], []
    total_ok = 0
    total_regions = 0
    for m, g in zip(maps, gts):
        labeled, n = label(g, STRUCT)
        total_regions += int(n)
        ok = labeled == 0
        total_ok += int(ok.sum())
        fp = ok.astype(float)
        pw = np.zeros_like(m, dtype=float)
        sizes = np.bincount(labeled.ravel())
        for r in range(1, n + 1):
            pw[labeled == r] = 1.0 / max(int(sizes[r]), 1)
        scores.append(m.ravel())
        fp_w.append(fp.ravel())
        pro_w.append(pw.ravel())
    if total_ok == 0 or total_regions == 0:
        raise ValueError("PRO requires background pixels and at least one observed anomaly region")
    scores = np.concatenate(scores)
    fp = np.concatenate(fp_w)
    pro = np.concatenate(pro_w)
    order = np.argsort(scores)[::-1]
    scores = scores[order]
    fp = np.cumsum(fp[order]) / total_ok
    pro = np.cumsum(pro[order]) / total_regions
    keep = np.append(np.diff(scores) != 0, True)
    fprs = np.clip(fp[keep], 0.0, 1.0)
    pros = np.clip(pro[keep], 0.0, 1.0)
    return np.concatenate(([0.0], fprs, [1.0])), np.concatenate(([0.0], pros, [1.0]))


def _trapezoid(x: np.ndarray, y: np.ndarray, x_max: float | None = None) -> float:
    """Trapezoidal integration with an optional interpolated upper bound."""
    from bisect import bisect

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    correction = 0.0
    if x_max is not None:
        if x_max not in x:
            ins = bisect(x, x_max)
            if 0 < ins < len(x):
                y_interp = y[ins - 1] + (y[ins] - y[ins - 1]) * (x_max - x[ins - 1]) / (x[ins] - x[ins - 1])
                correction = 0.5 * (y_interp + y[ins - 1]) * (x_max - x[ins - 1])
        mask = x <= x_max
        x, y = x[mask], y[mask]
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * (x[1:] - x[:-1])) + correction)


def aupro(maps: list[np.ndarray], gts: list[np.ndarray], fpr_limit: float = 0.3) -> float:
    fprs, pros = pro_curve(maps, gts)
    return _trapezoid(fprs, pros, x_max=fpr_limit) / fpr_limit


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "lo": float(np.quantile(means, alpha / 2)),
        "hi": float(np.quantile(means, 1 - alpha / 2)),
    }
