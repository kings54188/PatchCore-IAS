"""Flatten a completed group report into the per-category domain-result schema.

The few-shot runner stores ``metrics`` inside the group report; the unified
comparison script expects a top-level result with ``model``, ``domain``,
``category``, ``run_id`` and ``d1_sidecar_sha256``.  This adapter only copies
recorded values and never recomputes a metric.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

METRICS = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_30")


def flatten_group_metrics(path: str | Path) -> dict:
    path = Path(path)
    report = json.loads(path.read_text())
    metrics = report.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError(f"group report has no metrics object: {path}")
    for name in METRICS:
        value = metrics.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"invalid or missing {name}: {path}")
    for name in ("model", "domain", "category", "run_id", "d1_sidecar_sha256"):
        if not metrics.get(name):
            raise ValueError(f"missing {name}: {path}")
    result = dict(metrics)
    identity = report.get("identity", {})
    result.setdefault("shot", identity.get("shot"))
    result.setdefault("reference_seed", identity.get("reference_seed"))
    result["source_group"] = str(path)
    result["source_identity"] = report.get("identity")
    return result


def write_domain_results(matrix_root: str | Path, out: str | Path) -> dict:
    root, out = Path(matrix_root), Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    written = []
    for path in sorted(root.glob("*/shot*/seed*/metrics.json")):
        result = flatten_group_metrics(path)
        shot = result.get("shot")
        seed = result.get("reference_seed")
        if shot is None or seed is None:
            raise ValueError(f"missing shot/reference_seed: {path}")
        target = out / result["category"] / f"shot{shot}" / f"seed{seed}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"duplicate result target: {target}")
        target.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        written.append(str(target))
    if not written:
        raise ValueError("no completed group metrics found")
    return {"count": len(written), "files": written}


__all__ = ["flatten_group_metrics", "write_domain_results"]
