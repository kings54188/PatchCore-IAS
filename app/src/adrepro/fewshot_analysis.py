"""Aggregate the 30-group PatchCore few-shot matrix into shot/category/defect views.

Inputs are the existing per-group metrics files; no model is run here. Group
metrics are validated by ``result_analysis.records_from_metrics`` (including
the recorded image AUROC against prediction scores).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .result_analysis import CATEGORIES, METRICS, records_from_metrics

CATEGORY_LIST = tuple(CATEGORIES)


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values):
    values = [float(v) for v in values if _finite(v)]
    return float(np.mean(values)) if values else None


def _std(values):
    values = [float(v) for v in values if _finite(v)]
    return float(np.std(values, ddof=0)) if values else None


def load_fewshot_records(matrix_root: str | Path) -> list[dict]:
    root = Path(matrix_root)
    records = []
    for category in CATEGORY_LIST:
        for shot in (1, 4):
            for seed in (0, 1, 2):
                path = root / category / f"shot{shot}" / f"seed{seed}" / "metrics.json"
                if not path.is_file():
                    raise FileNotFoundError(f"missing group metrics: {path}")
                loaded = records_from_metrics(path, model="m0_patchcore", domain="d1", regime="fewshot")
                if len(loaded) != 1:
                    raise ValueError(f"unexpected record count: {path}")
                records.append(loaded[0])
    return records


def _group_key(record):
    return (record["category"], record["shot"])


def aggregate_fewshot(records: list[dict], *, rank_quantile: float = 0.2, top_k: int = 10) -> dict:
    if len(records) != 30:
        raise ValueError(f"expected 30 groups, got {len(records)}")
    keys = {(record["category"], record["shot"], record["seed"]) for record in records}
    expected = {(category, shot, seed) for category in CATEGORY_LIST for shot in (1, 4) for seed in (0, 1, 2)}
    if keys != expected:
        raise ValueError("incomplete 30-group matrix")
    per_group = []
    for record in sorted(records, key=lambda item: (item["shot"], item["category"], item["seed"])):
        per_group.append({
            "category": record["category"], "shot": record["shot"], "seed": record["seed"],
            "metrics": record["metrics"], "resources": record["resources"],
            "count": len(record["per_image"]),
        })

    per_category_shot = {}
    for category in CATEGORY_LIST:
        per_category_shot[category] = {}
        for shot in (1, 4):
            group = [r for r in records if r["category"] == category and r["shot"] == shot]
            per_category_shot[category][str(shot)] = {
                "seeds": [r["seed"] for r in group],
                "metrics": {name: {"mean": _mean([r["metrics"][name] for r in group]),
                                   "std": _std([r["metrics"][name] for r in group])}
                            for name in METRICS},
                "resources": {name: _mean([r["resources"].get(name) for r in group])
                              for name in ("inference_mean_seconds", "inference_p50_seconds",
                                           "inference_p95_seconds", "bank_build_seconds",
                                           "bank_vectors", "bank_bytes")},
            }

    macro = {}
    for shot in (1, 4):
        shot_records = [r for r in records if r["shot"] == shot]
        per_seed = {}
        for seed in (0, 1, 2):
            seed_records = [r for r in shot_records if r["seed"] == seed]
            per_seed[str(seed)] = {}
            for label, categories in (("five_class", CATEGORY_LIST),
                                      ("four_class_excluding_grid", tuple(c for c in CATEGORY_LIST if c != "grid"))):
                per_seed[str(seed)][label] = {
                    name: _mean([r["metrics"][name] for r in seed_records if r["category"] in categories])
                    for name in METRICS
                }
        macro[str(shot)] = {}
        for label in ("five_class", "four_class_excluding_grid"):
            macro[str(shot)][label] = {
                name: {"mean": _mean([per_seed[s][label][name] for s in per_seed]),
                       "std": _std([per_seed[s][label][name] for s in per_seed])}
                for name in METRICS
            }

    delta = {}
    for category in CATEGORY_LIST:
        delta[category] = {
            name: (per_category_shot[category]["4"]["metrics"][name]["mean"] -
                   per_category_shot[category]["1"]["metrics"][name]["mean"])
            for name in METRICS
        }
    macro_delta = {
        label: {name: macro["4"][label][name]["mean"] - macro["1"][label][name]["mean"] for name in METRICS}
        for label in ("five_class", "four_class_excluding_grid")
    }

    # Per-image ranks and miss counts, computed within each group.
    per_image = {}
    for record in records:
        rows = record["per_image"]
        normals = [row for row in rows if int(row["label"]) == 0]
        if not normals:
            raise ValueError("normal rows required")
        max_normal = max(float(row["score"]) for row in normals)
        anomalies = [row for row in rows if int(row["label"]) == 1]
        if not anomalies:
            raise ValueError("anomaly rows required")
        min_anomaly = min(float(row["score"]) for row in anomalies)
        order = sorted(rows, key=lambda row: (float(row["score"]), row["id"]))
        denominator = max(1, len(order) - 1)
        rank = {row["id"]: index / denominator for index, row in enumerate(order)}
        for row in rows:
            key = (record["shot"], record["category"], row["id"])
            item = per_image.setdefault(key, {
                "shot": record["shot"], "category": record["category"], "id": row["id"],
                "label": int(row["label"]), "defect_type": row["defect_type"],
                "gt_positive_pixels": row.get("gt_positive_pixels"),
                "pixel_auroc": row.get("pixel_auroc"), "pixel_ap": row.get("pixel_ap"),
                "scores": [], "ranks": [], "misses": 0, "false_alarms": 0, "groups": 0,
            })
            item["scores"].append(float(row["score"]))
            item["ranks"].append(float(rank[row["id"]]))
            item["misses"] += int(int(row["label"]) == 1 and float(row["score"]) <= max_normal)
            item["false_alarms"] += int(int(row["label"]) == 0 and float(row["score"]) >= min_anomaly)
            item["groups"] += 1
    for item in per_image.values():
        item["mean_score"] = _mean(item["scores"])
        item["mean_rank"] = _mean(item["ranks"])
        item["miss_rate"] = item["misses"] / item["groups"]
        item["false_alarm_rate"] = item["false_alarms"] / item["groups"]
        item["hard"] = bool(item["label"] == 1 and
                            (item["mean_rank"] <= rank_quantile or item["miss_rate"] >= 0.5))
        item["high_risk_normal"] = bool(item["label"] == 0 and item["mean_rank"] >= 1 - rank_quantile)
    image_rows = sorted(per_image.values(), key=lambda item: (item["shot"], item["category"], item["id"]))

    difficult_anomalies = {}
    high_risk_normals = {}
    high_score_normals = {}
    low_score_anomalies = {}
    for shot in (1, 4):
        for category in CATEGORY_LIST:
            subset = [item for item in image_rows if item["shot"] == shot and item["category"] == category]
            high_score_normals[f"{shot}/{category}"] = sorted(
                [item for item in subset if item["label"] == 0],
                key=lambda item: (-(item["mean_score"] or 0), item["id"]),
            )[:top_k]
            low_score_anomalies[f"{shot}/{category}"] = sorted(
                [item for item in subset if item["label"] == 1],
                key=lambda item: (item["mean_score"] if item["mean_score"] is not None else 0, item["id"]),
            )[:top_k]
            difficult_anomalies[f"{shot}/{category}"] = sorted(
                [item for item in subset if item["label"] == 1 and item["hard"]],
                key=lambda item: (-item["miss_rate"], item["mean_rank"] if item["mean_rank"] is not None else 1, item["id"]),
            )[:top_k]
            high_risk_normals[f"{shot}/{category}"] = sorted(
                [item for item in subset if item["label"] == 0 and item["high_risk_normal"]],
                key=lambda item: (-(item["mean_rank"] or 0), item["id"]),
            )[:top_k]

    defect_types = {}
    for shot in (1, 4):
        for category in CATEGORY_LIST:
            subset = [item for item in image_rows
                      if item["shot"] == shot and item["category"] == category and item["label"] == 1]
            groups = {}
            for item in subset:
                groups.setdefault(item["defect_type"], []).append(item)
            defect_types[f"{shot}/{category}"] = {
                defect: {
                    "count": len(items),
                    "mean_score": _mean([item["mean_score"] for item in items]),
                    "mean_rank": _mean([item["mean_rank"] for item in items]),
                    "mean_miss_rate": _mean([item["miss_rate"] for item in items]),
                    "mean_pixel_ap": _mean([item["pixel_ap"] for item in items]),
                    "min_gt_positive_pixels": min([item["gt_positive_pixels"] for item in items
                                                   if _finite(item["gt_positive_pixels"])], default=None),
                }
                for defect, items in sorted(groups.items())
            }

    difficult_categories = {}
    for shot in (1, 4):
        difficult_categories[str(shot)] = sorted(
            [{"category": category, **{name: per_category_shot[category][str(shot)]["metrics"][name]["mean"]
                                       for name in METRICS}}
             for category in CATEGORY_LIST],
            key=lambda item: (item["image_auroc"] if item["image_auroc"] is not None else 1,
                              item["pixel_ap"] if item["pixel_ap"] is not None else 1),
        )

    return {
        "schema": "fewshot-30-analysis-v1",
        "matrix_root": None,
        "group_count": len(records),
        "per_group": per_group,
        "per_category_shot": per_category_shot,
        "macro": macro,
        "delta_4_minus_1": delta,
        "macro_delta_4_minus_1": macro_delta,
        "per_image": image_rows,
        "difficult_anomalies": difficult_anomalies,
        "high_risk_normals": high_risk_normals,
        "high_score_normals": high_score_normals,
        "low_score_anomalies": low_score_anomalies,
        "defect_types": defect_types,
        "difficult_categories": difficult_categories,
        "ranking_note": "grid image AUROC is disclosure only; use four-class macro for model comparison",
        "rank_definition": f"percentile rank within each group; hard anomaly if mean rank <= {rank_quantile}",
    }


def write_fewshot_analysis(report: dict, out: str | Path, *, plot: bool = True) -> dict:
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    import csv

    with (out / "groups.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "shot", "seed", "count"] + list(METRICS) +
                        ["inference_mean_seconds", "inference_p50_seconds", "inference_p95_seconds",
                         "bank_build_seconds", "bank_vectors", "bank_bytes"])
        for row in report["per_group"]:
            writer.writerow([row["category"], row["shot"], row["seed"], row["count"]] +
                            [row["metrics"][name] for name in METRICS] +
                            [row["resources"].get(name) for name in
                             ("inference_mean_seconds", "inference_p50_seconds", "inference_p95_seconds",
                              "bank_build_seconds", "bank_vectors", "bank_bytes")])
    with (out / "category_shot.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["category", "shot"] + [f"{name}_mean" for name in METRICS] +
                        [f"{name}_std" for name in METRICS] + ["bank_vectors", "inference_p95_seconds"])
        for category in CATEGORY_LIST:
            for shot in (1, 4):
                item = report["per_category_shot"][category][str(shot)]
                writer.writerow([category, shot] + [item["metrics"][name]["mean"] for name in METRICS] +
                                [item["metrics"][name]["std"] for name in METRICS] +
                                [item["resources"].get("bank_vectors"), item["resources"].get("inference_p95_seconds")])
    with (out / "per_image.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["shot", "category", "id", "label", "defect_type", "gt_positive_pixels",
                         "mean_score", "mean_rank", "misses", "false_alarms", "groups", "pixel_auroc", "pixel_ap"])
        for row in report["per_image"]:
            writer.writerow([row["shot"], row["category"], row["id"], row["label"], row["defect_type"],
                             row["gt_positive_pixels"], row["mean_score"], row["mean_rank"],
                             row["misses"], row["false_alarms"], row["groups"], row["pixel_auroc"], row["pixel_ap"]])
    with (out / "defect_types.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["shot", "category", "defect_type", "count", "mean_score", "mean_rank",
                         "mean_miss_rate", "mean_pixel_ap", "min_gt_positive_pixels"])
        for key, defects in report["defect_types"].items():
            shot, category = key.split("/")
            for defect, item in defects.items():
                writer.writerow([shot, category, defect, item["count"], item["mean_score"], item["mean_rank"],
                                 item["mean_miss_rate"], item["mean_pixel_ap"], item["min_gt_positive_pixels"]])
    (out / "cases.json").write_text(json.dumps({
        "difficult_anomalies": report["difficult_anomalies"],
        "high_risk_normals": report["high_risk_normals"],
        "high_score_normals": report["high_score_normals"],
        "low_score_anomalies": report["low_score_anomalies"],
        "difficult_categories": report["difficult_categories"],
    }, indent=2, sort_keys=True, allow_nan=False) + "\n")
    plot_files = []
    if plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            plot_dir = out / "plots"; plot_dir.mkdir()
            x = np.arange(len(CATEGORY_LIST))
            for metric, filename, title in (("image_auroc", "image_auroc_by_category.png", "Image AUROC"),
                                            ("pixel_ap", "pixel_ap_by_category.png", "Pixel AP"),
                                            ("aupro_30", "aupro_by_category.png", "AU-PRO")):
                fig, ax = plt.subplots(figsize=(8, 3.6))
                width = 0.36
                for index, shot in enumerate((1, 4)):
                    ax.bar(x + (index - 0.5) * width,
                           [report["per_category_shot"][c][str(shot)]["metrics"][metric]["mean"] for c in CATEGORY_LIST],
                           width, label=f"{shot}-shot")
                ax.set_xticks(x, CATEGORY_LIST, rotation=20, ha="right")
                ax.set_ylim(0, 1.02); ax.set_title(title); ax.legend()
                fig.tight_layout(); path = plot_dir / filename; fig.savefig(path, dpi=150); plt.close(fig)
                plot_files.append(str(path))
            fig, ax = plt.subplots(figsize=(8, 3.6))
            for index, shot in enumerate((1, 4)):
                ax.bar(x + (index - 0.5) * 0.36,
                       [report["per_category_shot"][c][str(shot)]["metrics"]["image_auroc"]["mean"] for c in CATEGORY_LIST],
                       0.36, label=f"{shot}-shot")
            ax.set_xticks(x, CATEGORY_LIST, rotation=20, ha="right"); ax.set_title("1-shot vs 4-shot Image AUROC"); ax.legend()
            fig.tight_layout(); path = plot_dir / "delta_image_auroc.png"; fig.savefig(path, dpi=150); plt.close(fig)
            plot_files.append(str(path))
        except Exception as exc:
            (out / "plots.skipped.txt").write_text(f"plot generation skipped: {exc}\n")
    return {"summary": str(out / "summary.json"), "groups": str(out / "groups.csv"),
            "category_shot": str(out / "category_shot.csv"), "per_image": str(out / "per_image.csv"),
            "defect_types": str(out / "defect_types.csv"), "cases": str(out / "cases.json"), "plots": plot_files}


__all__ = ["load_fewshot_records", "aggregate_fewshot", "write_fewshot_analysis"]
