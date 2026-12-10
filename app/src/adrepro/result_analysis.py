"""Automated per-category analysis for measured experiment results.

The analyzer reads existing result files only.  It does not execute a model and
does not turn a missing measurement into a number: absent timing, memory or
case fields stay ``None`` and are listed as such.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np

METRICS = ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_30")
CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _read_json(path: Path) -> dict | list:
    return json.loads(Path(path).read_text())


def defect_type(image_id: str) -> str:
    parts = image_id.split("/")
    if len(parts) >= 3 and parts[0] == "test":
        return parts[1]
    return "unknown"


def label_from_id(image_id: str) -> int:
    return 0 if image_id.startswith("test/good/") else 1


def load_predictions(path: Path) -> dict[str, float]:
    raw = _read_json(path)
    if not isinstance(raw, list):
        raise ValueError(f"predictions must be a list: {path}")
    scores = {}
    for record in raw:
        key = record.get("id")
        if not isinstance(key, str) or key in scores:
            raise ValueError(f"missing or duplicate prediction id: {path}")
        value = record.get("score")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"non-finite prediction score: {key}")
        scores[key] = float(value)
    return scores


def _resources_from_metrics(data: dict, root: Path | None = None) -> dict:
    metrics = data.get("metrics", data)
    bank = data.get("bank", metrics.get("bank", {})) if isinstance(data, dict) else {}
    stats = bank.get("statistics", {}) if isinstance(bank, dict) else {}
    result = {
        "inference_mean_seconds": metrics.get("inference_mean_seconds"),
        "inference_p50_seconds": metrics.get("inference_p50_seconds"),
        "inference_p95_seconds": metrics.get("inference_p95_seconds"),
        "model_mean_seconds": metrics.get("model_mean_seconds"),
        "model_p50_seconds": metrics.get("model_p50_seconds"),
        "model_p95_seconds": metrics.get("model_p95_seconds"),
        "end_to_end_mean_seconds": metrics.get("end_to_end_mean_seconds"),
        "end_to_end_p50_seconds": metrics.get("end_to_end_p50_seconds"),
        "end_to_end_p95_seconds": metrics.get("end_to_end_p95_seconds"),
        "bank_build_seconds": metrics.get("bank_build_seconds", stats.get("build_seconds")),
        "bank_vectors": metrics.get("bank_vectors", stats.get("coreset_vectors")),
        "bank_bytes": metrics.get("bank_bytes", metrics.get("bank_file_bytes")),
        "model_weights_bytes": metrics.get("model_weights_bytes", metrics.get("model_weights_file_bytes", metrics.get("weights_bytes"))),
        "gpu_peak_bytes": metrics.get("torch_peak_allocated_bytes", stats.get("torch_peak_allocated_bytes")),
        "gpu_peak_scope": "PyTorch allocator peak; excludes external FAISS allocations" if metrics.get("torch_peak_allocated_bytes") or stats.get("torch_peak_allocated_bytes") else None,
    }
    if result["bank_bytes"] is None and root is not None:
        bank_file = Path(root) / "bank/bank.npy"
        if bank_file.is_file():
            result["bank_bytes"] = bank_file.stat().st_size
    if result["bank_vectors"] is None and isinstance(bank, dict) and isinstance(bank.get("shape"), list):
        result["bank_vectors"] = int(bank["shape"][0])
    return result


def _record(
    *,
    model: str,
    domain: str,
    regime: str,
    category: str,
    shot: int | None,
    seed: int | None,
    metrics: dict,
    per_image: list[dict],
    predictions: dict[str, float],
    resources: dict,
    provenance: Iterable[str],
) -> dict:
    if category not in CATEGORIES:
        raise ValueError(f"unsupported category: {category}")
    if set(predictions) != {row["id"] for row in per_image}:
        raise ValueError(f"prediction/per-image ID mismatch: {category}")
    for row in per_image:
        row["score"] = predictions[row["id"]]
        row.setdefault("label", label_from_id(row["id"]))
        row.setdefault("defect_type", defect_type(row["id"]))
        if "gt_positive_pixels" not in row:
            row["gt_positive_pixels"] = None
    labels = [int(row["label"]) for row in per_image]
    scores = [float(row["score"]) for row in per_image]
    if set(labels) != {0, 1}:
        raise ValueError(f"both image classes required: {category}")
    from sklearn.metrics import average_precision_score, roc_auc_score

    computed_auroc = float(roc_auc_score(labels, scores))
    computed_ap = float(average_precision_score(labels, scores))
    for name, value in zip(("image_auroc", "image_ap"), (computed_auroc, computed_ap)):
        recorded = metrics.get(name)
        if not _finite(recorded) or abs(float(recorded) - value) > 1e-6:
            raise ValueError(f"recorded {name} does not match prediction scores: {category}")
    for name in METRICS:
        if not _finite(metrics.get(name)):
            raise ValueError(f"missing {name}: {category}")
    return {
        "model": model,
        "domain": domain,
        "regime": regime,
        "category": category,
        "shot": shot,
        "seed": seed,
        "metrics": {name: float(metrics[name]) for name in METRICS},
        "resources": resources,
        "per_image": sorted(per_image, key=lambda row: row["id"]),
        "provenance": sorted(set(str(p) for p in provenance)),
        "image_score_definition": "recorded model image score; not recomputed from maps",
    }


def records_from_patchcore_v5(summary_path: str | Path, *, fullshot_summary: str | Path | None = None) -> list[dict]:
    summary_path = Path(summary_path)
    summary = _read_json(summary_path)
    fullshot_rows = {}
    if fullshot_summary is not None and Path(fullshot_summary).is_file():
        fullshot = _read_json(Path(fullshot_summary))
        fullshot_rows = {row["category"]: row for row in fullshot.get("rows", [])}
    records = []
    for category, block in summary.get("categories", {}).items():
        source_run = Path(block["source_run"])
        predictions_path = source_run / "predictions.json"
        if not predictions_path.is_file():
            predictions_path = source_run / "inference/predictions.json"
        if not predictions_path.is_file():
            raise FileNotFoundError(f"predictions not found for {category}: {source_run}")
        predictions = load_predictions(predictions_path)
        resources = {}
        source_metrics = source_run / "metrics.json"
        if source_metrics.is_file():
            resources = _resources_from_metrics(_read_json(source_metrics), source_run)
        row = fullshot_rows.get(category)
        if row:
            for name in ("inference_mean_seconds", "inference_p50_seconds", "inference_p95_seconds"):
                if resources.get(name) is None and _finite(row.get(name)):
                    resources[name] = float(row[name])
            if resources.get("gpu_peak_bytes") is None and _finite(row.get("gpu_sampled_peak_mib")):
                resources["gpu_peak_bytes"] = int(row["gpu_sampled_peak_mib"] * 1024 * 1024)
                resources["gpu_peak_scope"] = "1-second sampled device memory, not a continuous peak"
            if resources.get("bank_bytes") is None and _finite(row.get("bank_bytes")):
                resources["bank_bytes"] = int(row["bank_bytes"])
            if resources.get("model_weights_bytes") is None and _finite(row.get("model_weights_bytes")):
                resources["model_weights_bytes"] = int(row["model_weights_bytes"])
        # grid's source metrics are absent; use its bank sidecar for the resource record.
        if not resources:
            bank_json = source_run / "bank/bank.json"
            if bank_json.is_file():
                resources = _resources_from_metrics({"bank": _read_json(bank_json)}, source_run)
        records.append(_record(
            model="m0_patchcore", domain="d1", regime="fullshot", category=category,
            shot=-1, seed=None, metrics=block["metrics"], per_image=[dict(row) for row in block["per_image"]],
            predictions=predictions, resources=resources,
            provenance=[summary_path, predictions_path, source_metrics] if source_metrics.is_file() else [summary_path, predictions_path],
        ))
    return records


def records_from_metrics(path: str | Path, *, model: str | None = None, domain: str | None = None,
                         regime: str | None = None, category: str | None = None) -> list[dict]:
    path = Path(path)
    data = _read_json(path)
    if not isinstance(data, dict):
        raise ValueError("metrics record must be a JSON object")
    metrics = data.get("metrics", data)
    identity = data.get("identity", {}) if isinstance(data.get("identity"), dict) else {}
    category = category or metrics.get("category") or identity.get("category") or data.get("category")
    domain = domain or identity.get("domain") or metrics.get("domain") or data.get("domain") or "d1"
    regime = regime or identity.get("experiment") or metrics.get("regime") or ("fewshot" if identity.get("shot") in (1, 4) else "fullshot")
    model = model or data.get("model") or "m0_patchcore"
    shot = identity.get("shot", metrics.get("shot"))
    seed = identity.get("reference_seed", metrics.get("reference_seed"))
    if category not in CATEGORIES:
        raise ValueError(f"unsupported category: {category}")
    candidates = [path.parent / "inference/predictions.json", path.parent / "predictions.json"]
    pred_path = next((p for p in candidates if p.is_file()), None)
    per_image = metrics.get("per_image") or data.get("per_image")
    if pred_path is not None:
        predictions = load_predictions(pred_path)
        if not per_image:
            per_image = [{"id": key, "label": label_from_id(key), "defect_type": defect_type(key),
                          "gt_positive_pixels": None, "pixel_auroc": None, "pixel_ap": None}
                         for key in predictions]
    else:
        if not per_image or any("score" not in row for row in per_image):
            raise FileNotFoundError(f"predictions or per-image scores required: {path}")
        predictions = {row["id"]: float(row["score"]) for row in per_image}
        pred_path = path
    resources = _resources_from_metrics(data, path.parent)
    return [_record(model=model, domain=domain, regime=regime, category=category, shot=shot, seed=seed,
                    metrics=metrics, per_image=[dict(row) for row in per_image], predictions=predictions,
                    resources=resources, provenance=[path, pred_path])]


def _case_list(rows: list[dict], *, reverse: bool, limit: int) -> list[dict]:
    ordered = sorted(rows, key=lambda row: float(row["score"]), reverse=reverse)[:limit]
    return [{"id": row["id"], "label": int(row["label"]), "defect_type": row["defect_type"],
             "score": float(row["score"]), "gt_positive_pixels": row.get("gt_positive_pixels"),
             "pixel_auroc": row.get("pixel_auroc"), "pixel_ap": row.get("pixel_ap")} for row in ordered]


def analyze_records(records: list[dict], *, top_k: int = 5) -> dict:
    by_category = {}
    for record in records:
        key = record["category"]
        if key in by_category:
            raise ValueError(f"duplicate category record: {key}")
        by_category[key] = record
    if set(by_category) != set(CATEGORIES):
        raise ValueError(f"five categories required, got {sorted(by_category)}")
    details = {}
    for category in CATEGORIES:
        record = by_category[category]
        rows = record["per_image"]
        normals = [row for row in rows if int(row["label"]) == 0]
        anomalies = [row for row in rows if int(row["label"]) == 1]
        max_normal = max(float(row["score"]) for row in normals)
        min_anomaly = min(float(row["score"]) for row in anomalies)
        by_defect = {}
        for row in anomalies:
            group = by_defect.setdefault(row["defect_type"], [])
            group.append(row)
        defect_summary = {}
        for defect, group in sorted(by_defect.items()):
            aucs = [float(row["pixel_auroc"]) for row in group if _finite(row.get("pixel_auroc"))]
            aps = [float(row["pixel_ap"]) for row in group if _finite(row.get("pixel_ap"))]
            pixels = [int(row["gt_positive_pixels"]) for row in group if _finite(row.get("gt_positive_pixels"))]
            defect_summary[defect] = {
                "count": len(group),
                "score_mean": float(np.mean([row["score"] for row in group])),
                "score_min": float(min(row["score"] for row in group)),
                "score_max": float(max(row["score"] for row in group)),
                "pixel_auroc_mean": float(np.mean(aucs)) if aucs else None,
                "pixel_ap_mean": float(np.mean(aps)) if aps else None,
                "gt_positive_pixels_min": min(pixels) if pixels else None,
                "gt_positive_pixels_median": float(np.median(pixels)) if pixels else None,
                "below_max_normal": int(sum(float(row["score"]) <= max_normal for row in group)),
            }
        small = sorted(
            [row for row in anomalies if _finite(row.get("gt_positive_pixels")) and int(row["gt_positive_pixels"]) > 0],
            key=lambda row: int(row["gt_positive_pixels"]),
        )[:top_k]
        details[category] = {
            "model": record["model"],
            "domain": record["domain"],
            "regime": record["regime"],
            "shot": record["shot"],
            "seed": record["seed"],
            "metrics": record["metrics"],
            "resources": record["resources"],
            "counts": {"normal": len(normals), "anomaly": len(anomalies)},
            "score_separation": {
                "max_normal": max_normal,
                "min_anomaly": min_anomaly,
                "gap": min_anomaly - max_normal,
                "anomalies_at_or_below_max_normal": int(sum(float(row["score"]) <= max_normal for row in anomalies)),
                "normals_at_or_above_min_anomaly": int(sum(float(row["score"]) >= min_anomaly for row in normals)),
            },
            "high_score_normals": _case_list(normals, reverse=True, limit=top_k),
            "low_score_anomalies": _case_list(anomalies, reverse=False, limit=top_k),
            "small_defects": [
                {"id": row["id"], "defect_type": row["defect_type"], "gt_positive_pixels": int(row["gt_positive_pixels"]),
                 "pixel_auroc": row.get("pixel_auroc"), "pixel_ap": row.get("pixel_ap"), "score": float(row["score"])}
                for row in small
            ],
            "defect_types": defect_summary,
            "empty_observation_anomalies": [row["id"] for row in anomalies if row.get("gt_positive_pixels") == 0],
        }
    macro = {}
    for label, categories in (("five_class", CATEGORIES), ("four_class_excluding_grid", tuple(c for c in CATEGORIES if c != "grid"))):
        macro[label] = {name: float(np.mean([details[c]["metrics"][name] for c in categories])) for name in METRICS}
    resource_fields = ("inference_mean_seconds", "inference_p50_seconds", "inference_p95_seconds",
                       "model_mean_seconds", "model_p50_seconds", "model_p95_seconds",
                       "end_to_end_mean_seconds", "end_to_end_p50_seconds", "end_to_end_p95_seconds",
                       "bank_build_seconds", "bank_vectors", "bank_bytes", "model_weights_bytes", "gpu_peak_bytes")
    macro_resources = {}
    for name in resource_fields:
        values = [details[c]["resources"].get(name) for c in CATEGORIES]
        values = [float(v) for v in values if _finite(v)]
        macro_resources[name] = float(np.mean(values)) if values else None
    return {
        "schema": "result-analysis-v1",
        "protocol_version": "crop224-empty-gt-v4",
        "ranking_note": "grid image AUROC is disclosure only; use four-class macro for model comparison",
        "categories": details,
        "macro": macro,
        "macro_resources": macro_resources,
        "missing_resource_fields": {c: [name for name in resource_fields if details[c]["resources"].get(name) is None] for c in CATEGORIES},
    }


def write_analysis(report: dict, records: list[dict], out: str | Path) -> dict:
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out / "summary.csv").open("x", newline="") as handle:
        fields = ["model", "domain", "regime", "shot", "seed", "category"] + list(METRICS) + [
            "inference_mean_seconds", "inference_p50_seconds", "inference_p95_seconds",
            "bank_build_seconds", "bank_vectors", "bank_bytes", "model_weights_bytes", "gpu_peak_bytes"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for category in CATEGORIES:
            detail = report["categories"][category]
            row = {"model": detail["model"], "domain": detail["domain"], "regime": detail["regime"],
                   "shot": detail["shot"], "seed": detail["seed"], "category": category, **detail["metrics"]}
            row.update({name: detail["resources"].get(name) for name in fields if name in detail["resources"]})
            writer.writerow(row)
    with (out / "per_image.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "domain", "regime", "shot", "seed", "category", "id", "label", "defect_type",
                         "score", "gt_positive_pixels", "pixel_auroc", "pixel_ap"])
        for record in records:
            for row in record["per_image"]:
                writer.writerow([record["model"], record["domain"], record["regime"], record["shot"], record["seed"],
                                 record["category"], row["id"], int(row["label"]), row["defect_type"],
                                 float(row["score"]), row.get("gt_positive_pixels"), row.get("pixel_auroc"), row.get("pixel_ap")])
    (out / "cases.json").write_text(json.dumps({
        c: {"high_score_normals": report["categories"][c]["high_score_normals"],
            "low_score_anomalies": report["categories"][c]["low_score_anomalies"],
            "small_defects": report["categories"][c]["small_defects"],
            "defect_types": report["categories"][c]["defect_types"]}
        for c in CATEGORIES
    }, indent=2, sort_keys=True, allow_nan=False) + "\n")

    plot_files = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_dir = out / "plots"
        plot_dir.mkdir()
        cats = list(CATEGORIES)
        x = np.arange(len(cats))
        for metric, filename, title in (
            ("image_auroc", "image_auroc_by_category.png", "Image AUROC"),
            ("pixel_ap", "pixel_ap_by_category.png", "Pixel AP"),
            ("aupro_30", "aupro_by_category.png", "AU-PRO (FPR<=0.3)"),
        ):
            fig, ax = plt.subplots(figsize=(8, 3.6))
            ax.bar(x, [report["categories"][c]["metrics"][metric] for c in cats])
            ax.set_xticks(x, cats, rotation=20, ha="right")
            ax.set_ylim(0, 1.02)
            ax.set_title(title)
            fig.tight_layout()
            path = plot_dir / filename
            fig.savefig(path, dpi=150)
            plt.close(fig)
            plot_files.append(str(path))

        fig, ax = plt.subplots(figsize=(8, 3.6))
        for index, category in enumerate(cats):
            detail = report["categories"][category]
            normals = [row["score"] for row in records[[r["category"] for r in records].index(category)]["per_image"] if row["label"] == 0]
            anomalies = [row["score"] for row in records[[r["category"] for r in records].index(category)]["per_image"] if row["label"] == 1]
            ax.scatter(np.full(len(normals), index - 0.12), normals, s=12, label="normal" if index == 0 else None)
            ax.scatter(np.full(len(anomalies), index + 0.12), anomalies, s=12, label="anomaly" if index == 0 else None)
        ax.set_xticks(x, cats, rotation=20, ha="right")
        ax.set_title("Image scores")
        ax.legend()
        fig.tight_layout()
        path = plot_dir / "image_scores.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        plot_files.append(str(path))

        fig, ax = plt.subplots(figsize=(8, 3.6))
        for index, category in enumerate(cats):
            detail = report["categories"][category]
            points = [(row["gt_positive_pixels"], row["pixel_ap"]) for row in detail["small_defects"] if row["pixel_ap"] is not None]
            if points:
                ax.scatter([p[0] for p in points], [p[1] for p in points], label=category)
        ax.set_xlabel("GT positive pixels")
        ax.set_ylabel("pixel AP")
        ax.set_title("Smallest observed defects")
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = plot_dir / "small_defects.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        plot_files.append(str(path))
    except Exception as exc:
        (out / "plots.skipped.txt").write_text(f"plot generation skipped: {exc}\n")
    return {"summary": str(out / "summary.json"), "csv": str(out / "summary.csv"),
            "per_image": str(out / "per_image.csv"), "cases": str(out / "cases.json"), "plots": plot_files}


__all__ = ["METRICS", "CATEGORIES", "defect_type", "label_from_id", "load_predictions",
           "records_from_patchcore_v5", "records_from_metrics", "analyze_records", "write_analysis"]
