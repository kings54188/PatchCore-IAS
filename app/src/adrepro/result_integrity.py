"""Completeness and identity checks for a finished experiment group.

These checks read files and never infer missing numbers.  A group is complete
only when the registered state is complete, the metrics are finite, the
per-image IDs match the predictions, and the bank/run records exist.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

METRICS = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_30")
CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read(path: Path):
    return json.loads(Path(path).read_text())


def check_metrics(path: str | Path) -> dict:
    path = Path(path)
    errors = []
    try:
        data = _read(path)
    except Exception as exc:
        return {"ok": False, "errors": [f"unreadable metrics: {exc}"], "metrics": None}
    metrics = data.get("metrics", data)
    for name in METRICS:
        value = metrics.get(name)
        if not _finite(value) or not 0 <= float(value) <= 1:
            errors.append(f"invalid {name}")
    count = metrics.get("count", data.get("count"))
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        errors.append("invalid count")
    per_image = metrics.get("per_image") or data.get("per_image")
    if per_image is not None:
        if not isinstance(per_image, list) or len(per_image) != count:
            errors.append("per_image length mismatch")
        else:
            ids = [row.get("id") for row in per_image]
            if any(not isinstance(value, str) for value in ids) or len(ids) != len(set(ids)):
                errors.append("per_image IDs missing or duplicated")
    return {"ok": not errors, "errors": errors, "metrics": metrics, "count": count}


def check_predictions(path: str | Path, expected_count: int | None = None) -> dict:
    path = Path(path)
    errors = []
    try:
        data = _read(path)
    except Exception as exc:
        return {"ok": False, "errors": [f"unreadable predictions: {exc}"], "ids": set()}
    if not isinstance(data, list) or not data:
        return {"ok": False, "errors": ["predictions must be a nonempty list"], "ids": set()}
    ids = set()
    for row in data:
        key = row.get("id") if isinstance(row, dict) else None
        score = row.get("score") if isinstance(row, dict) else None
        if not isinstance(key, str) or key in ids:
            errors.append("missing or duplicate prediction id")
            continue
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            errors.append(f"non-finite score: {key}")
        ids.add(key)
    if expected_count is not None and len(ids) != expected_count:
        errors.append(f"prediction count {len(ids)} != {expected_count}")
    return {"ok": not errors, "errors": errors, "ids": ids}


def check_completed_group(run_dir: str | Path, *, model: str, category: str | None = None) -> dict:
    run_dir = Path(run_dir)
    errors: list[str] = []
    warnings: list[str] = []
    if not run_dir.is_dir() or run_dir.is_symlink():
        return {"status": "missing", "ok": False, "errors": ["run directory missing"], "warnings": []}
    state_path = run_dir / "state.json"
    legacy_path = run_dir / "run_state.json"
    if state_path.is_file():
        state = _read(state_path)
        if state.get("status") != "complete":
            return {"status": state.get("status", "unknown"), "ok": False,
                    "errors": ["run is not complete"], "warnings": []}
    elif legacy_path.is_file():
        state = _read(legacy_path)
        if state.get("status") != "COMPLETE":
            return {"status": state.get("status", "unknown"), "ok": False,
                    "errors": ["legacy run is not complete"], "warnings": []}
    else:
        return {"status": "unregistered", "ok": False, "errors": ["no registered state"], "warnings": []}

    metrics_path = run_dir / "metrics.json"
    metrics = check_metrics(metrics_path) if metrics_path.is_file() else {"ok": False, "errors": ["metrics.json missing"], "count": None}
    errors.extend(metrics["errors"])
    predictions_path = next((p for p in (run_dir / "inference/predictions.json", run_dir / "predictions.json") if p.is_file()), None)
    if predictions_path is None:
        errors.append("predictions.json missing")
    else:
        predictions = check_predictions(predictions_path, metrics.get("count"))
        errors.extend(predictions["errors"])
        if metrics.get("ok") and "per_image" in (metrics.get("metrics") or {}):
            per_ids = {row["id"] for row in metrics["metrics"]["per_image"]}
            if per_ids != predictions["ids"]:
                errors.append("prediction IDs differ from per_image IDs")
    if model in ("m0_patchcore", "m2_anomalydino"):
        if not (run_dir / "bank/bank.npy").is_file():
            errors.append("bank/bank.npy missing")
        if not (run_dir / "bank/bank.json").is_file():
            errors.append("bank/bank.json missing")
    if model in ("m0_patchcore", "m1_efficientad", "m2_anomalydino"):
        if not ((run_dir / "inference/run.json").is_file() or (run_dir / "run_identity.json").is_file()):
            errors.append("run identity record missing")
    if model == "m1_efficientad":
        for name in ("completion.json", "final/checkpoint.pt", "final/metadata.json", "calibration.json",
                     "split.json", "penalty_manifest.json", "teacher_statistics.json"):
            if not (run_dir / name).is_file():
                errors.append(f"{name} missing")
    if category is not None and metrics.get("metrics"):
        actual = metrics["metrics"].get("category")
        if actual is not None and actual != category:
            errors.append(f"category mismatch: {actual} != {category}")
    return {"status": "complete" if not errors else "incomplete", "ok": not errors,
            "errors": errors, "warnings": warnings}


def check_patchcore_v5(summary_path: str | Path) -> dict:
    path = Path(summary_path)
    errors = []
    try:
        data = _read(path)
    except Exception as exc:
        return {"ok": False, "errors": [f"unreadable summary: {exc}"]}
    categories = data.get("categories", {})
    if set(categories) != set(CATEGORIES):
        errors.append(f"categories mismatch: {sorted(categories)}")
    for category, block in categories.items():
        metrics = block.get("metrics", {})
        for name in METRICS:
            value = metrics.get(name)
            if not _finite(value) or not 0 <= float(value) <= 1:
                errors.append(f"{category}: invalid {name}")
        per_image = block.get("per_image", [])
        if not per_image:
            errors.append(f"{category}: empty per_image")
        ids = [row.get("id") for row in per_image]
        if len(ids) != len(set(ids)):
            errors.append(f"{category}: duplicate per_image ID")
        source = Path(block.get("source_run", ""))
        if not source.is_dir():
            errors.append(f"{category}: source_run missing")
        if not (source / "predictions.json").is_file() and not (source / "inference/predictions.json").is_file():
            errors.append(f"{category}: predictions missing")
    return {"ok": not errors, "errors": errors, "categories": sorted(categories)}
