"""CPU/GPU layer-by-layer consistency for one PatchCore few-shot group.

Reads the existing prediction bundles (scores, patch scores, nearest-neighbour
distances/indices, maps) and reports raw differences.  It never executes a
model.  Numerical tolerances are diagnostic gates, not proof of correctness.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

CORE_MODEL_FIELDS = ("backbone", "layers", "input_shape", "patchsize", "k",
                     "coreset", "sampler", "embedding_dimension", "coreset_seed")
LAYERS = ("map", "patch_scores", "neighbor_distances", "neighbor_indices")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json(path: Path):
    return json.loads(path.read_text())


def group_key(path: Path) -> tuple:
    # path = <category>/shot<shot>/seed<seed>/metrics.json
    return (path.parents[2].name, int(path.parents[1].name.replace("shot", "")),
            int(path.parents[0].name.replace("seed", "")))


def discover_groups(root: str | Path) -> dict[tuple, Path]:
    root = Path(root)
    groups = {}
    for path in root.glob("*/shot*/seed*/metrics.json"):
        groups[group_key(path)] = path.parent
    return groups


def _identity_summary(identity: dict) -> dict:
    config = identity.get("model_config", {})
    return {
        "category": identity.get("category"), "shot": identity.get("shot"),
        "reference_seed": identity.get("reference_seed"), "domain": identity.get("domain"),
        "protocol_version": identity.get("protocol_version"),
        "reference_manifest_sha256": identity.get("reference_manifest_sha256"),
        "frozen_manifest_sha256": identity.get("frozen_manifest_sha256"),
        "d1_sidecar_sha256": identity.get("d1_sidecar_sha256"),
        "weights_sha256": identity.get("weights_sha256"),
        "model_core": {field: config.get(field) for field in CORE_MODEL_FIELDS},
        "backend": config.get("backend"), "faiss": config.get("faiss"),
    }


def _metrics_summary(metrics: dict) -> dict:
    return {name: metrics.get(name) for name in ("image_auroc", "image_ap", "pixel_auroc", "pixel_ap", "aupro_30")}


def summarize_group(group: str | Path, *, load_arrays: bool = True) -> dict:
    group = Path(group)
    report = _json(group / "metrics.json")
    metrics = report.get("metrics", report)
    identity = report.get("identity", {})
    bank_meta = _json(group / "bank/bank.json") if (group / "bank/bank.json").is_file() else {}
    predictions = _json(group / "inference/predictions.json")
    labels = {row["id"]: int(row["label"]) for row in metrics.get("per_image", [])}
    records = {}
    for record in predictions:
        item = {"id": record["id"], "score": float(record["score"]), "label": labels.get(record["id"]),
                "input_sha256": record.get("input_sha256"), "map_sha256": record.get("map_sha256")}
        if load_arrays:
            for layer, field in (("map", "map"), ("patch_scores", "patch_scores"),
                                 ("neighbor_distances", "neighbor_distances"),
                                 ("neighbor_indices", "neighbor_indices")):
                path = record.get(field)
                if not path:
                    stage = record.get("stage_files", {}).get(field, {})
                    path = stage.get("path")
                if not path:
                    raise ValueError(f"missing {layer} for {record['id']}")
                array = np.load(group / "inference" / path, allow_pickle=False)
                if not np.isfinite(array).all():
                    raise ValueError(f"non-finite {layer} for {record['id']}")
                item[layer] = array
        records[record["id"]] = item
    run = _json(group / "inference/run.json") if (group / "inference/run.json").is_file() else {}
    return {
        "group": group,
        "category": metrics.get("category"), "shot": identity.get("shot"), "seed": identity.get("reference_seed"),
        "identity": _identity_summary(identity),
        "metrics": _metrics_summary(metrics),
        "count": metrics.get("count"),
        "bank": {"shape": bank_meta.get("shape"),
                 "vectors": (bank_meta.get("statistics", {}).get("coreset_vectors")
                             or (bank_meta.get("shape") or [None])[0]),
                 "build_seconds": (bank_meta.get("statistics", {}).get("build_seconds")
                                   or bank_meta.get("statistics", {}).get("bank_build_seconds")),
                 "file_sha256": bank_meta.get("bank_file_sha256"),
                 "bytes": (group / "bank/bank.npy").stat().st_size if (group / "bank/bank.npy").is_file() else None},
        "runtime": run.get("runtime", {}),
        "predictions": records,
    }


def _comparison_arrays(left: np.ndarray, right: np.ndarray) -> dict:
    left = np.asarray(left); right = np.asarray(right)
    if left.shape != right.shape:
        return {"shape_mismatch": [list(left.shape), list(right.shape)], "identical_shape": False}
    if left.size == 0:
        return {"shape_mismatch": None, "identical_shape": True, "finite": True}
    lf = left.astype(np.float64).ravel(); rf = right.astype(np.float64).ravel()
    diff = lf - rf
    finite = bool(np.isfinite(lf).all() and np.isfinite(rf).all())
    denominator = np.maximum(np.abs(lf), 1e-12)
    correlation = None
    if lf.size > 1 and np.std(lf) > 0 and np.std(rf) > 0:
        correlation = float(np.corrcoef(lf, rf)[0, 1])
    return {
        "shape_mismatch": None, "identical_shape": True, "finite": finite,
        "max_abs_diff": float(np.max(np.abs(diff))) if finite else None,
        "mean_abs_diff": float(np.mean(np.abs(diff))) if finite else None,
        "rmse": float(np.sqrt(np.mean(diff ** 2))) if finite else None,
        "max_rel_diff": float(np.max(np.abs(diff) / denominator)) if finite else None,
        "correlation": correlation,
    }


def _score_comparison(cpu: dict, gpu: dict) -> dict:
    ids = sorted(cpu["predictions"])
    if set(ids) != set(gpu["predictions"]):
        return {"id_mismatch": True}
    labels = [cpu["predictions"][key]["label"] for key in ids]
    cs = np.asarray([cpu["predictions"][key]["score"] for key in ids], dtype=float)
    gs = np.asarray([gpu["predictions"][key]["score"] for key in ids], dtype=float)
    diff = cs - gs
    from scipy.stats import spearmanr
    from sklearn.metrics import average_precision_score, roc_auc_score
    correlation = float(spearmanr(cs, gs).statistic) if len(ids) > 2 else None
    result = {"id_mismatch": False, "count": len(ids), "max_abs_diff": float(np.max(np.abs(diff))),
              "mean_abs_diff": float(np.mean(np.abs(diff))), "max_rel_diff": float(np.max(np.abs(diff) / np.maximum(np.abs(cs), 1e-12))),
              "spearman": correlation,
              "cpu_auroc": float(roc_auc_score(labels, cs)), "gpu_auroc": float(roc_auc_score(labels, gs)),
              "auroc_delta": float(roc_auc_score(labels, gs) - roc_auc_score(labels, cs)),
              "cpu_ap": float(average_precision_score(labels, cs)), "gpu_ap": float(average_precision_score(labels, gs)),
              "ap_delta": float(average_precision_score(labels, gs) - average_precision_score(labels, cs))}
    return result


def compare_group(cpu_group: str | Path, gpu_group: str | Path, *,
                  max_score_abs: float = 1e-3, max_map_rmse: float = 1e-3,
                  min_map_corr: float = 0.99, min_nn_agreement: float = 0.99,
                  max_metric_delta: float = 0.005) -> dict:
    cpu = summarize_group(cpu_group)
    gpu = summarize_group(gpu_group)
    identity_errors = []
    for field in ("category", "shot", "reference_seed", "domain", "protocol_version",
                  "reference_manifest_sha256", "frozen_manifest_sha256", "d1_sidecar_sha256", "weights_sha256"):
        if cpu["identity"].get(field) != gpu["identity"].get(field):
            identity_errors.append(f"{field} mismatch")
    for field in CORE_MODEL_FIELDS:
        if cpu["identity"]["model_core"].get(field) != gpu["identity"]["model_core"].get(field):
            identity_errors.append(f"model_core.{field} mismatch")
    if cpu["runtime"].get("backend") != "cpu":
        identity_errors.append("CPU group runtime backend is not cpu")
    if gpu["runtime"].get("backend") != "gpu":
        identity_errors.append("GPU group runtime backend is not gpu")
    if not gpu["runtime"].get("gpu_name") or not gpu["runtime"].get("cuda_version"):
        identity_errors.append("GPU runtime evidence missing")
    score = _score_comparison(cpu, gpu)
    layer_rows = []
    if not score.get("id_mismatch"):
        for image_id in sorted(cpu["predictions"]):
            row = {"id": image_id}
            for layer in LAYERS:
                row[layer] = _comparison_arrays(cpu["predictions"][image_id][layer], gpu["predictions"][image_id][layer])
            row["nn_agreement"] = (float(np.mean(cpu["predictions"][image_id]["neighbor_indices"] ==
                                                 gpu["predictions"][image_id]["neighbor_indices"]))
                                   if cpu["predictions"][image_id]["neighbor_indices"].shape ==
                                   gpu["predictions"][image_id]["neighbor_indices"].shape else None)
            layer_rows.append(row)
    map_rmse = [row["map"].get("rmse") for row in layer_rows if row["map"].get("rmse") is not None]
    map_corr = [row["map"].get("correlation") for row in layer_rows if row["map"].get("correlation") is not None]
    nn_agree = [row["nn_agreement"] for row in layer_rows if row["nn_agreement"] is not None]
    metric_deltas = {name: gpu["metrics"][name] - cpu["metrics"][name] for name in cpu["metrics"]}
    gate = {
        "identity_ok": not identity_errors,
        "ids_ok": not score.get("id_mismatch", False),
        "all_shapes_ok": all(row[layer].get("identical_shape") for row in layer_rows for layer in LAYERS),
        "all_finite": all(row[layer].get("finite") for row in layer_rows for layer in LAYERS),
        "score_max_abs_ok": score.get("max_abs_diff", float("inf")) <= max_score_abs,
        "map_rmse_ok": bool(map_rmse) and max(map_rmse) <= max_map_rmse,
        "map_corr_ok": bool(map_corr) and min(map_corr) >= min_map_corr,
        "nn_agreement_ok": bool(nn_agree) and min(nn_agree) >= min_nn_agreement,
        "metric_delta_ok": all(abs(value) <= max_metric_delta for value in metric_deltas.values()),
    }
    gate["smoke_ok"] = all(gate.values())
    return {
        "schema": "cpu-gpu-fewshot-consistency-v1",
        "cpu_group": str(cpu_group), "gpu_group": str(gpu_group),
        "identity": {"cpu": cpu["identity"], "gpu": gpu["identity"], "errors": identity_errors},
        "bank": {"cpu": cpu["bank"], "gpu": gpu["bank"], "shape_equal": cpu["bank"]["shape"] == gpu["bank"]["shape"]},
        "score": score, "metrics": {"cpu": cpu["metrics"], "gpu": gpu["metrics"], "delta": metric_deltas},
        "layers": layer_rows,
        "aggregate": {"map_rmse_max": max(map_rmse) if map_rmse else None,
                      "map_corr_min": min(map_corr) if map_corr else None,
                      "nn_agreement_min": min(nn_agree) if nn_agree else None},
        "tolerances": {"max_score_abs": max_score_abs, "max_map_rmse": max_map_rmse,
                       "min_map_corr": min_map_corr, "min_nn_agreement": min_nn_agreement,
                       "max_metric_delta": max_metric_delta},
        "gate": gate,
    }


def write_comparison(report: dict, out: str | Path) -> dict:
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    import csv
    with (out / "layers.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "layer", "shape_ok", "finite", "max_abs_diff", "mean_abs_diff", "rmse",
                         "max_rel_diff", "correlation", "nn_agreement"])
        for row in report["layers"]:
            for layer in LAYERS:
                item = row[layer]
                writer.writerow([row["id"], layer, item.get("identical_shape"), item.get("finite"),
                                 item.get("max_abs_diff"), item.get("mean_abs_diff"), item.get("rmse"),
                                 item.get("max_rel_diff"), item.get("correlation"),
                                 row["nn_agreement"] if layer == "neighbor_indices" else ""])
    return {"json": str(out / "comparison.json"), "layers": str(out / "layers.csv")}
