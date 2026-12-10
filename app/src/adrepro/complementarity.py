"""Cross-model error/complementarity analysis from per-sample scores.

AUROC alone cannot establish complementarity.  This module aligns sample IDs,
uses explicit per-model normal-score operating points, reports rank-based hard
cases, and only then computes an exploratory rank-average fusion.  With fewer
than two models it returns an explicit ``insufficient_models`` status.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

REQUIRED_FIELDS = ("id", "label", "category", "defect_type", "score")


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate(samples: list[dict]) -> list[dict]:
    ids = set()
    output = []
    for row in samples:
        missing = [field for field in REQUIRED_FIELDS if field not in row]
        if missing:
            raise ValueError(f"missing sample fields {missing}: {row}")
        if row["id"] in ids:
            raise ValueError(f"duplicate sample id: {row['id']}")
        ids.add(row["id"])
        if int(row["label"]) not in (0, 1):
            raise ValueError(f"invalid label: {row['id']}")
        if not _finite(row["score"]):
            raise ValueError(f"non-finite score: {row['id']}")
        output.append({"id": str(row["id"]), "label": int(row["label"]), "category": str(row["category"]),
                       "defect_type": str(row["defect_type"]), "score": float(row["score"])})
    if not output:
        raise ValueError("no samples")
    if {row["label"] for row in output} != {0, 1}:
        raise ValueError("both image classes required")
    return sorted(output, key=lambda row: row["id"])


def align_samples(samples_by_model: Mapping[str, list[dict]]) -> dict[str, list[dict]]:
    """Require identical sample IDs and labels across models; preserve category/defect."""
    if not samples_by_model:
        raise ValueError("at least one model required")
    aligned = {}
    reference = None
    reference_id = None
    for model, samples in samples_by_model.items():
        rows = _validate(samples)
        key = [(row["id"], row["label"], row["category"], row["defect_type"]) for row in rows]
        if reference is None:
            reference, reference_id = key, model
        elif key != reference:
            raise ValueError(f"sample alignment differs between {reference_id} and {model}")
        aligned[model] = rows
    return aligned


def _rank_percentiles(rows: list[dict]) -> dict[str, float]:
    order = sorted(rows, key=lambda row: (row["score"], row["id"]))
    count = len(order)
    if count == 1:
        return {order[0]["id"]: 0.5}
    return {row["id"]: index / (count - 1) for index, row in enumerate(order)}


def _threshold(rows: list[dict], mode: str) -> float:
    normals = [row["score"] for row in rows if row["label"] == 0]
    if not normals:
        raise ValueError("normal samples required")
    if mode == "normal_max":
        return float(max(normals))
    if mode == "normal_q95":
        return float(np.quantile(normals, 0.95))
    raise ValueError("threshold_mode must be normal_max or normal_q95")


def _operating(rows: list[dict], threshold: float, ranks: dict[str, float], rank_quantile: float) -> dict:
    fn = [row for row in rows if row["label"] == 1 and row["score"] <= threshold]
    fp = [row for row in rows if row["label"] == 0 and row["score"] > threshold]
    hard = [row for row in rows if row["label"] == 1 and ranks[row["id"]] <= rank_quantile]
    return {
        "threshold": threshold,
        "false_negatives": [row["id"] for row in fn],
        "false_positives": [row["id"] for row in fp],
        "hard_anomalies": [row["id"] for row in hard],
        "fn_rate_anomaly": len(fn) / max(1, sum(row["label"] == 1 for row in rows)),
        "fp_rate_normal": len(fp) / max(1, sum(row["label"] == 0 for row in rows)),
    }


def _per_defect(rows: list[dict], ranks: dict[str, float], rank_quantile: float) -> dict:
    groups = {}
    for row in rows:
        groups.setdefault(row["defect_type"], []).append(row)
    result = {}
    for defect, group in sorted(groups.items()):
        anomalies = [row for row in group if row["label"] == 1]
        result[defect] = {
            "count": len(group),
            "anomaly_count": len(anomalies),
            "mean_rank_percentile": float(np.mean([ranks[row["id"]] for row in group])),
            "hard_count": int(sum(ranks[row["id"]] <= rank_quantile for row in anomalies)),
        }
    return result


def _pairwise_spearman(aligned: dict[str, list[dict]]) -> dict:
    from scipy.stats import spearmanr

    models = sorted(aligned)
    ids = [row["id"] for row in aligned[models[0]]]
    values = {model: np.asarray([next(row["score"] for row in aligned[model] if row["id"] == key) for key in ids])
              for model in models}
    result = {}
    for i, left in enumerate(models):
        for right in models[i + 1:]:
            rho = float(spearmanr(values[left], values[right]).statistic)
            result[f"{left}__{right}"] = rho if math.isfinite(rho) else None
    return result


def analyze_complementarity(samples_by_model: Mapping[str, list[dict]], *, rank_quantile: float = 0.2) -> dict:
    if not 0 <= rank_quantile <= 1:
        raise ValueError("rank_quantile must be in [0,1]")
    aligned = align_samples(samples_by_model)
    models = sorted(aligned)
    ranks = {model: _rank_percentiles(aligned[model]) for model in models}
    operations = {}
    for mode in ("normal_max", "normal_q95"):
        per_model = {}
        for model in models:
            threshold = _threshold(aligned[model], mode)
            per_model[model] = _operating(aligned[model], threshold, ranks[model], rank_quantile)
        all_ids = [row["id"] for row in aligned[models[0]]]
        labels = {row["id"]: row["label"] for row in aligned[models[0]]}
        common_fn = [key for key in all_ids if labels[key] == 1 and all(key in per_model[m]["false_negatives"] for m in models)]
        unique_fn = {}
        for model in models:
            others = [m for m in models if m != model]
            unique_fn[model] = [key for key in per_model[model]["false_negatives"]
                                if all(key not in per_model[m]["false_negatives"] for m in others)]
        common_fp = [key for key in all_ids if labels[key] == 0 and all(key in per_model[m]["false_positives"] for m in models)]
        common_hard = [key for key in all_ids if labels[key] == 1 and all(key in per_model[m]["hard_anomalies"] for m in models)]
        unique_hard = {}
        for model in models:
            others = [m for m in models if m != model]
            unique_hard[model] = [key for key in per_model[model]["hard_anomalies"]
                                  if all(key not in per_model[m]["hard_anomalies"] for m in others)]
        operations[mode] = {
            "per_model": per_model,
            "common_false_negatives": common_fn,
            "unique_false_negatives": unique_fn,
            "common_false_positives": common_fp,
            "common_hard_anomalies": common_hard,
            "unique_hard_anomalies": unique_hard,
        }

    result = {
        "schema": "model-complementarity-v1",
        "models": models,
        "sample_count": len(aligned[models[0]]),
        "status": "analyzed" if len(models) >= 2 else "insufficient_models",
        "rank_quantile": rank_quantile,
        "operating_points": operations,
        "per_model": {},
        "per_defect_by_model": {},
        "calibration": {
            "pairwise_spearman": _pairwise_spearman(aligned) if len(models) >= 2 else {},
            "note": "Scores are not assumed comparable across models; rank-based fusion is exploratory.",
        },
        "fusion": None,
        "limitations": [
            "Operating points are descriptive, derived from normal scores, not tuned on test labels.",
            "Common/unique errors are not causal claims and do not establish complementarity by themselves.",
            "Fusion is exploratory and must not be reported as a formal model selection result.",
        ],
    }
    for model in models:
        normals = [row["score"] for row in aligned[model] if row["label"] == 0]
        anomalies = [row["score"] for row in aligned[model] if row["label"] == 1]
        result["per_model"][model] = {
            "normal_mean": float(np.mean(normals)),
            "normal_std": float(np.std(normals)),
            "anomaly_mean": float(np.mean(anomalies)),
            "anomaly_std": float(np.std(anomalies)),
            "normal_min": float(min(normals)),
            "normal_max": float(max(normals)),
            "anomaly_min": float(min(anomalies)),
            "anomaly_max": float(max(anomalies)),
        }
        result["per_defect_by_model"][model] = _per_defect(aligned[model], ranks[model], rank_quantile)

    if len(models) >= 2:
        from sklearn.metrics import average_precision_score, roc_auc_score

        labels = np.asarray([row["label"] for row in aligned[models[0]]])
        single = {}
        for model in models:
            scores = np.asarray([row["score"] for row in aligned[model]])
            single[model] = {"image_auroc": float(roc_auc_score(labels, scores)),
                             "image_ap": float(average_precision_score(labels, scores))}
        fused_rank = np.zeros(len(labels), dtype=float)
        for model in models:
            fused_rank += np.asarray([ranks[model][row["id"]] for row in aligned[models[0]]])
        fused_rank /= len(models)
        result["fusion"] = {
            "method": "mean of per-model percentile ranks",
            "image_auroc": float(roc_auc_score(labels, fused_rank)),
            "image_ap": float(average_precision_score(labels, fused_rank)),
            "single_model": single,
            "gain_vs_best_single_auroc": float(roc_auc_score(labels, fused_rank) - max(v["image_auroc"] for v in single.values())),
            "note": "Exploratory; no threshold fitting and no significance test.",
        }
    return result


def write_complementarity(report: dict, aligned: Mapping[str, list[dict]], out: str | Path) -> dict:
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "complementarity.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out / "per_model.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "normal_mean", "normal_std", "anomaly_mean", "anomaly_std",
                         "normal_min", "normal_max", "anomaly_min", "anomaly_max"])
        for model, row in report["per_model"].items():
            writer.writerow([model] + [row[name] for name in ("normal_mean", "normal_std", "anomaly_mean",
                                                              "anomaly_std", "normal_min", "normal_max",
                                                              "anomaly_min", "anomaly_max")])
    with (out / "common_cases.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["operating_point", "kind", "model", "sample_id", "label", "category", "defect_type"])
        for mode, block in report["operating_points"].items():
            meta = {row["id"]: row for row in aligned[report["models"][0]]}
            for key in block["common_false_negatives"]:
                row = meta[key]
                writer.writerow([mode, "common_false_negative", "all", key, row["label"], row["category"], row["defect_type"]])
            for model, keys in block["unique_false_negatives"].items():
                for key in keys:
                    row = meta[key]
                    writer.writerow([mode, "unique_false_negative", model, key, row["label"], row["category"], row["defect_type"]])
            for key in block["common_false_positives"]:
                row = meta[key]
                writer.writerow([mode, "common_false_positive", "all", key, row["label"], row["category"], row["defect_type"]])
    return {"json": str(out / "complementarity.json"), "per_model": str(out / "per_model.csv"),
            "common_cases": str(out / "common_cases.csv")}


__all__ = ["align_samples", "analyze_complementarity", "write_complementarity"]
