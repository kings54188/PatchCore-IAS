#!/usr/bin/env python3
"""Exp5 Phase 0 Diagnosis:
Task 1: Argmax spatial location analysis on holdout_421 (online four-window + M0 + Agg-2).
Task 2: Development set (dev_182) evaluation with the exact exp4 online four-window + M0 + Agg-2 pipeline.

Read-only with respect to app source code, archived M0 banks, datasets, and thesis files.
All outputs are written into experiments/exp5_fw_bank_diagnosis/.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_SRC = REPO_ROOT / "app" / "src"
EXP4_DIR = REPO_ROOT / "experiments" / "exp4_online_fourwindow_holdout"

for p in (APP_SRC, EXP4_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from adrepro.system_inference import (  # noqa: E402
    AGG2_TOP_K,
    CATEGORIES,
    TILES_C,
    FullShotPredictor,
    resolve_backend,
)
from run_exp4 import (  # noqa: E402
    collect_bank_shas,
    compute_image_metrics,
    macro_mean,
    now_iso,
    resolve_data_root,
    verify_dataset_files,
)

OUT_DIR = Path(__file__).resolve().parent
HOLDOUT_SPLIT_PATH = REPO_ROOT / "splits" / "holdout_421.json"
DEV_SPLIT_PATH = REPO_ROOT / "splits" / "dev_182.json"
EXP4_SCORES_CSV = EXP4_DIR / "per_image_scores.csv"

CENTER_LOW = 16
CENTER_HIGH = 240  # half-open [16, 240) x [16, 240)

_EDGE_MASK_256 = np.ones((256, 256), dtype=bool)
_EDGE_MASK_256[CENTER_LOW:CENTER_HIGH, CENTER_LOW:CENTER_HIGH] = False


def analyze_canvas(fused_256: np.ndarray) -> dict:
    """Locate argmax (y, x) on 256x256 canvas and check edge band membership."""
    if fused_256.shape != (256, 256) or not np.isfinite(fused_256).all():
        raise ValueError(f"Invalid fused 256x256 canvas: shape={fused_256.shape}")

    flat = fused_256.ravel()
    argmax_flat = int(np.argmax(flat))
    argmax_y, argmax_x = divmod(argmax_flat, 256)
    in_center = (CENTER_LOW <= argmax_y < CENTER_HIGH) and (CENTER_LOW <= argmax_x < CENTER_HIGH)
    in_edge_band = not in_center

    # Supplementary diagnostics (top-256 edge fraction, center vs edge max)
    top_idx = np.argpartition(flat, -AGG2_TOP_K)[-AGG2_TOP_K:]
    edge_flat = _EDGE_MASK_256.ravel()
    top256_edge_count = int(edge_flat[top_idx].sum())
    top256_edge_frac = float(top256_edge_count / AGG2_TOP_K)

    center_max = float(fused_256[CENTER_LOW:CENTER_HIGH, CENTER_LOW:CENTER_HIGH].max())
    edge_max = float(fused_256[_EDGE_MASK_256].max())
    center_agg2 = float(
        np.mean(np.sort(fused_256[CENTER_LOW:CENTER_HIGH, CENTER_LOW:CENTER_HIGH].ravel())[-AGG2_TOP_K:])
    )

    return {
        "argmax_y": int(argmax_y),
        "argmax_x": int(argmax_x),
        "in_edge_band": bool(in_edge_band),
        "argmax_val": float(flat[argmax_flat]),
        "center_max": center_max,
        "edge_max": edge_max,
        "edge_minus_center_max": float(edge_max - center_max),
        "top256_edge_count": top256_edge_count,
        "top256_edge_frac": top256_edge_frac,
        "center_only_agg2": center_agg2,
    }


def summarize_edge_stats(records: list[dict]) -> dict:
    """Summarize edge-band argmax rates overall and by category x label."""
    def _group_stats(items: list[dict]) -> dict:
        n = len(items)
        if n == 0:
            return {
                "n": 0,
                "edge_count": 0,
                "center_count": 0,
                "edge_rate": None,
                "mean_top256_edge_frac": None,
                "median_top256_edge_frac": None,
                "mean_agg2": None,
                "mean_center_only_agg2": None,
                "mean_edge_minus_center_max": None,
            }
        edge_count = sum(1 for x in items if x["in_edge_band"])
        top_fracs = [x["top256_edge_frac"] for x in items]
        agg2s = [x["agg2_score"] for x in items]
        c_agg2s = [x["center_only_agg2"] for x in items]
        diffs = [x["edge_minus_center_max"] for x in items]
        return {
            "n": n,
            "edge_count": edge_count,
            "center_count": n - edge_count,
            "edge_rate": float(edge_count / n),
            "mean_top256_edge_frac": float(np.mean(top_fracs)),
            "median_top256_edge_frac": float(np.median(top_fracs)),
            "mean_agg2": float(np.mean(agg2s)),
            "mean_center_only_agg2": float(np.mean(c_agg2s)),
            "mean_edge_minus_center_max": float(np.mean(diffs)),
        }

    per_cat = {}
    for cat in CATEGORIES:
        cat_items = [r for r in records if r["category"] == cat]
        norm_items = [r for r in cat_items if r["label"] == 0]
        anom_items = [r for r in cat_items if r["label"] == 1]
        per_cat[cat] = {
            "all": _group_stats(cat_items),
            "normal": _group_stats(norm_items),
            "anomaly": _group_stats(anom_items),
        }

    all_norm = [r for r in records if r["label"] == 0]
    all_anom = [r for r in records if r["label"] == 1]
    return {
        "per_category": per_cat,
        "micro_overall": {
            "all": _group_stats(records),
            "normal": _group_stats(all_norm),
            "anomaly": _group_stats(all_anom),
        },
        "macro_normal_edge_rate": macro_mean([per_cat[c]["normal"]["edge_rate"] for c in CATEGORIES]),
        "macro_anomaly_edge_rate": macro_mean([per_cat[c]["anomaly"]["edge_rate"] for c in CATEGORIES]),
        "macro_normal_mean_top256_edge_frac": macro_mean(
            [per_cat[c]["normal"]["mean_top256_edge_frac"] for c in CATEGORIES]
        ),
        "macro_anomaly_mean_top256_edge_frac": macro_mean(
            [per_cat[c]["anomaly"]["mean_top256_edge_frac"] for c in CATEGORIES]
        ),
    }


def load_exp4_scores() -> dict[tuple[str, str], float]:
    if not EXP4_SCORES_CSV.is_file():
        return {}
    out = {}
    with EXP4_SCORES_CSV.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[(row["category"], row["image_id"])] = float(row["agg2_score"])
    return out


def validate_splits(holdout_payload: dict, dev_payload: dict) -> tuple[list[dict], list[dict]]:
    h_rows = holdout_payload["rows"]
    d_rows = dev_payload["rows"]

    if len(h_rows) != 421:
        raise RuntimeError(f"Expected 421 holdout rows, got {len(h_rows)}")
    if len(d_rows) != 182:
        raise RuntimeError(f"Expected 182 dev rows, got {len(d_rows)}")

    d_norm = sum(1 for r in d_rows if int(r["label"]) == 0)
    d_anom = sum(1 for r in d_rows if int(r["label"]) == 1)
    if d_norm != 60 or d_anom != 122:
        raise RuntimeError(f"Expected dev 60 normal / 122 anomaly, got {d_norm} / {d_anom}")

    h_norm = sum(1 for r in h_rows if int(r["label"]) == 0)
    h_anom = sum(1 for r in h_rows if int(r["label"]) == 1)
    if h_norm != 142 or h_anom != 279:
        raise RuntimeError(f"Expected holdout 142 normal / 279 anomaly, got {h_norm} / {h_anom}")

    return h_rows, d_rows


def run_smoke(h_rows: list[dict], d_rows: list[dict], data_root: Path, backend: str | None) -> int:
    print(f"[{now_iso()}] === EXP5 SMOKE TEST ===", flush=True)
    resolved = resolve_backend(backend)
    exp4_scores = load_exp4_scores()
    for cat in CATEGORIES:
        predictor = FullShotPredictor(cat, backend=resolved)
        h_sample = next(r for r in h_rows if r["category"] == cat and int(r["label"]) == 0)
        d_sample = next(r for r in d_rows if r["category"] == cat and int(r["label"]) == 1)
        for tag, s in (("holdout_norm", h_sample), ("dev_anom", d_sample)):
            with Image.open(data_root / cat / s["image"]) as im:
                _, st_fw = predictor.predict_four_window(im.convert("RGB"))
            fused = np.asarray(st_fw["smoothed"], dtype=np.float32)
            info = analyze_canvas(fused)
            agg2 = float(st_fw["image_score"])
            diff_str = ""
            if tag == "holdout_norm" and (cat, s["image"]) in exp4_scores:
                diff = abs(agg2 - exp4_scores[(cat, s["image"])])
                diff_str = f" | exp4_diff={diff:.2e}"
            print(
                f"[{now_iso()}] SMOKE {cat:10s} {tag:12s} {s['image']} | "
                f"argmax=({info['argmax_y']:3d},{info['argmax_x']:3d}) edge={info['in_edge_band']} "
                f"top256_edge={info['top256_edge_frac']:.3f} agg2={agg2:.4f}{diff_str}",
                flush=True,
            )
        del predictor
        gc.collect()
    print(f"[{now_iso()}] === EXP5 SMOKE TEST PASSED ===", flush=True)
    return 0


def run_full(
    h_rows: list[dict],
    d_rows: list[dict],
    data_root: Path,
    backend: str | None,
    *,
    verify_sha: bool,
) -> None:
    started_iso = now_iso()
    t_all = time.perf_counter()
    resolved = resolve_backend(backend)
    print(f"[{now_iso()}] Starting Exp5 Phase 0 Diagnosis (holdout_421 + dev_182)", flush=True)
    print(f"[{now_iso()}] backend={resolved}, data_root={data_root}", flush=True)

    banks_before = collect_bank_shas()
    verify_dataset_files(h_rows, data_root, verify_sha=verify_sha)
    verify_dataset_files(d_rows, data_root, verify_sha=verify_sha)
    print(f"[{now_iso()}] Verified 5 M0 banks, 421 holdout images, and 182 dev images.", flush=True)

    exp4_scores = load_exp4_scores()

    holdout_diag_records: list[dict] = []
    dev_diag_records: list[dict] = []
    dev_per_image_rows: list[dict] = []

    dev_per_cat_fw: dict[str, dict] = {}
    dev_per_cat_agg0: dict[str, dict] = {}
    dev_per_cat_agg1: dict[str, dict] = {}
    dev_per_cat_center_only: dict[str, dict] = {}
    holdout_per_cat_center_only: dict[str, dict] = {}
    dev_per_cat_counts: dict[str, dict] = {}
    timing_per_cat: dict[str, dict] = {}

    exp4_diffs: list[float] = []

    for cat in CATEGORIES:
        cat_t0 = time.perf_counter()
        cat_h = sorted([r for r in h_rows if r["category"] == cat], key=lambda x: x["image"])
        cat_d = sorted([r for r in d_rows if r["category"] == cat], key=lambda x: x["image"])

        print(
            f"[{now_iso()}] [{cat}] Loading M0 predictor "
            f"(holdout={len(cat_h)}, dev={len(cat_d)})...",
            flush=True,
        )
        predictor = FullShotPredictor(cat, backend=resolved)
        load_s = float(predictor.load_seconds)

        # ---- Task 1: holdout_421 argmax location analysis ----
        h_wall_s = 0.0
        h_model_s = 0.0
        h_labels: list[int] = []
        h_center_agg2_scores: list[float] = []
        for idx, r in enumerate(cat_h, start=1):
            img_id = r["image"]
            lbl = int(r["label"])
            with Image.open(data_root / cat / img_id) as im:
                rgb = im.convert("RGB")
                t0 = time.perf_counter()
                _, st_fw = predictor.predict_four_window(rgb)
                h_wall_s += time.perf_counter() - t0
                h_model_s += float(st_fw.get("model_seconds", 0.0))

            fused = np.asarray(st_fw["smoothed"], dtype=np.float32)
            agg2 = float(st_fw["image_score"])
            info = analyze_canvas(fused)

            if (cat, img_id) in exp4_scores:
                exp4_diffs.append(abs(agg2 - exp4_scores[(cat, img_id)]))

            holdout_diag_records.append(
                {
                    "image_id": img_id,
                    "category": cat,
                    "label": lbl,
                    "defect_type": r.get("defect_type", ""),
                    "agg2_score": agg2,
                    "agg0_score": float(st_fw["agg0_score"]),
                    "agg1_score": float(st_fw["agg1_score"]),
                    **info,
                }
            )
            h_labels.append(lbl)
            h_center_agg2_scores.append(info["center_only_agg2"])

            if idx % 30 == 0 or idx == len(cat_h):
                print(
                    f"[{now_iso()}] [{cat}] holdout {idx}/{len(cat_h)} (wall={h_wall_s:.1f}s)",
                    flush=True,
                )

        holdout_per_cat_center_only[cat] = compute_image_metrics(h_labels, h_center_agg2_scores)

        # ---- Task 2: dev_182 evaluation ----
        d_wall_s = 0.0
        d_model_s = 0.0
        d_labels: list[int] = []
        d_agg2: list[float] = []
        d_agg0: list[float] = []
        d_agg1: list[float] = []
        d_center_agg2: list[float] = []

        for idx, r in enumerate(cat_d, start=1):
            img_id = r["image"]
            lbl = int(r["label"])
            with Image.open(data_root / cat / img_id) as im:
                rgb = im.convert("RGB")
                t0 = time.perf_counter()
                _, st_fw = predictor.predict_four_window(rgb)
                d_wall_s += time.perf_counter() - t0
                d_model_s += float(st_fw.get("model_seconds", 0.0))

            fused = np.asarray(st_fw["smoothed"], dtype=np.float32)
            agg2 = float(st_fw["image_score"])
            agg0 = float(st_fw["agg0_score"])
            agg1 = float(st_fw["agg1_score"])
            info = analyze_canvas(fused)

            d_labels.append(lbl)
            d_agg2.append(agg2)
            d_agg0.append(agg0)
            d_agg1.append(agg1)
            d_center_agg2.append(info["center_only_agg2"])

            dev_per_image_rows.append(
                {
                    "image_id": img_id,
                    "category": cat,
                    "label": lbl,
                    "agg2_score": agg2,
                    "defect_type": r.get("defect_type", ""),
                    "agg0_score": agg0,
                    "agg1_score": agg1,
                }
            )
            dev_diag_records.append(
                {
                    "image_id": img_id,
                    "category": cat,
                    "label": lbl,
                    "defect_type": r.get("defect_type", ""),
                    "agg2_score": agg2,
                    "agg0_score": agg0,
                    "agg1_score": agg1,
                    **info,
                }
            )

        del predictor
        gc.collect()

        dev_per_cat_counts[cat] = {
            "total": len(cat_d),
            "normal": sum(1 for x in d_labels if x == 0),
            "anomaly": sum(1 for x in d_labels if x == 1),
        }
        dev_per_cat_fw[cat] = compute_image_metrics(d_labels, d_agg2)
        dev_per_cat_agg0[cat] = compute_image_metrics(d_labels, d_agg0)
        dev_per_cat_agg1[cat] = compute_image_metrics(d_labels, d_agg1)
        dev_per_cat_center_only[cat] = compute_image_metrics(d_labels, d_center_agg2)

        cat_wall = time.perf_counter() - cat_t0
        timing_per_cat[cat] = {
            "load_seconds": load_s,
            "holdout_wall_seconds": h_wall_s,
            "holdout_model_seconds": h_model_s,
            "holdout_mean_ms_per_image": 1000.0 * h_wall_s / len(cat_h),
            "dev_wall_seconds": d_wall_s,
            "dev_model_seconds": d_model_s,
            "dev_mean_ms_per_image": 1000.0 * d_wall_s / len(cat_d),
            "category_total_seconds": cat_wall,
        }

        h_norm_cat = [x for x in holdout_diag_records if x["category"] == cat and x["label"] == 0]
        h_anom_cat = [x for x in holdout_diag_records if x["category"] == cat and x["label"] == 1]
        h_norm_edge = sum(1 for x in h_norm_cat if x["in_edge_band"])
        h_anom_edge = sum(1 for x in h_anom_cat if x["in_edge_band"])
        dm = dev_per_cat_fw[cat]
        print(
            f"[{now_iso()}] [{cat}] DONE ({cat_wall:.1f}s) | "
            f"Holdout edge_argmax: norm={h_norm_edge}/{len(h_norm_cat)} ({100*h_norm_edge/len(h_norm_cat):.1f}%), "
            f"anom={h_anom_edge}/{len(h_anom_cat)} ({100*h_anom_edge/len(h_anom_cat):.1f}%) | "
            f"Dev FW-M0-Agg2: AUROC={dm['image_auroc']:.4f}, "
            f"FPR@1={dm['fpr_at_tpr1_float']:.4f} ({dm['fpr_at_tpr1_count']['fp']}/{dm['fpr_at_tpr1_count']['n_norm']}), "
            f"Margin={dm['margin']:+.4f}, NormMax={dm['normal_max']:.4f}",
            flush=True,
        )

    banks_after = collect_bank_shas()
    banks_unchanged = all(
        banks_before[c]["file_sha256_runtime"] == banks_after[c]["file_sha256_runtime"] for c in CATEGORIES
    )

    total_seconds = time.perf_counter() - t_all
    finished_iso = now_iso()

    # ---- Write Task 1 artifact: argmax_locations.csv (exact requested columns) ----
    argmax_csv = OUT_DIR / "argmax_locations.csv"
    argmax_fields = [
        "image_id",
        "category",
        "label",
        "argmax_y",
        "argmax_x",
        "in_edge_band",
        "agg2_score",
    ]
    with argmax_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=argmax_fields)
        writer.writeheader()
        for r in holdout_diag_records:
            writer.writerow({k: r[k] for k in argmax_fields})

    # ---- Write Task 1 summary JSON (with parity check vs exp4 + center-only diagnostic) ----
    holdout_edge_summary = summarize_edge_stats(holdout_diag_records)
    dev_edge_summary = summarize_edge_stats(dev_diag_records)
    img_metric_keys = ("image_auroc", "image_ap", "fpr_at_tpr1_float", "margin", "normal_max", "min_anomaly")

    argmax_summary = {
        "schema": "exp5-argmax-location-diagnosis-v1",
        "started_at": started_iso,
        "finished_at": finished_iso,
        "total_seconds": float(total_seconds),
        "center_roi_256": {
            "y_range_half_open": [CENTER_LOW, CENTER_HIGH],
            "x_range_half_open": [CENTER_LOW, CENTER_HIGH],
            "edge_definition": "y < 16 or y >= 240 or x < 16 or x >= 240",
        },
        "exp4_parity_check": {
            "compared_images": len(exp4_diffs),
            "max_abs_diff_agg2": float(max(exp4_diffs)) if exp4_diffs else None,
            "mean_abs_diff_agg2": float(np.mean(exp4_diffs)) if exp4_diffs else None,
        },
        "holdout_421": holdout_edge_summary,
        "holdout_421_center_only_agg2_counterfactual": {
            "description": "Counterfactual image-level metrics if Agg-2 (K=256) is evaluated only inside [16:240)x[16:240) of the same fused 256x256 map",
            "per_category": holdout_per_cat_center_only,
            "macro": {k: macro_mean([holdout_per_cat_center_only[c][k] for c in CATEGORIES]) for k in img_metric_keys},
        },
        "dev_182_edge_summary": dev_edge_summary,
        "m0_banks_unchanged": bool(banks_unchanged),
    }
    with (OUT_DIR / "argmax_summary.json").open("w", encoding="utf-8") as f:
        json.dump(argmax_summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

    # ---- Write Task 2 artifacts: dev_per_image_scores.csv & dev_results.json ----
    dev_csv = OUT_DIR / "dev_per_image_scores.csv"
    dev_csv_fields = [
        "image_id",
        "category",
        "label",
        "agg2_score",
        "defect_type",
        "agg0_score",
        "agg1_score",
    ]
    with dev_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dev_csv_fields)
        writer.writeheader()
        for row in dev_per_image_rows:
            writer.writerow(row)

    dev_macro_fw = {k: macro_mean([dev_per_cat_fw[c][k] for c in CATEGORIES]) for k in img_metric_keys}
    dev_macro_agg0 = {k: macro_mean([dev_per_cat_agg0[c][k] for c in CATEGORIES]) for k in img_metric_keys}
    dev_macro_agg1 = {k: macro_mean([dev_per_cat_agg1[c][k] for c in CATEGORIES]) for k in img_metric_keys}
    dev_macro_center_only = {
        k: macro_mean([dev_per_cat_center_only[c][k] for c in CATEGORIES]) for k in img_metric_keys
    }

    dev_results = {
        "schema": "exp5-online-fourwindow-dev182-v1",
        "started_at": started_iso,
        "finished_at": finished_iso,
        "total_seconds": float(total_seconds),
        "config": {
            "inference_module": "app/src/adrepro/system_inference.py",
            "four_window_method": "FullShotPredictor.predict_four_window",
            "backend": resolved,
            "tiles": [list(t) for t in TILES_C],
            "canvas_size": [256, 256],
            "tile_size": [224, 224],
            "agg2_top_k": int(AGG2_TOP_K),
            "split_file": str(DEV_SPLIT_PATH.relative_to(REPO_ROOT)),
            "data_root": str(data_root),
            "categories": list(CATEGORIES),
            "m0_banks": banks_before,
            "m0_banks_unchanged": bool(banks_unchanged),
        },
        "counts": {
            "total": sum(v["total"] for v in dev_per_cat_counts.values()),
            "normal": sum(v["normal"] for v in dev_per_cat_counts.values()),
            "anomaly": sum(v["anomaly"] for v in dev_per_cat_counts.values()),
            "per_category": dev_per_cat_counts,
        },
        "online_four_window_m0_agg2": {
            "per_category": dev_per_cat_fw,
            "macro": dev_macro_fw,
        },
        "online_four_window_m0_diagnostics": {
            "agg0": {"per_category": dev_per_cat_agg0, "macro": dev_macro_agg0},
            "agg1": {"per_category": dev_per_cat_agg1, "macro": dev_macro_agg1},
            "center_only_agg2": {"per_category": dev_per_cat_center_only, "macro": dev_macro_center_only},
        },
        "timing": {
            "total_seconds": float(total_seconds),
            "holdout_wall_seconds_total": float(sum(v["holdout_wall_seconds"] for v in timing_per_cat.values())),
            "dev_wall_seconds_total": float(sum(v["dev_wall_seconds"] for v in timing_per_cat.values())),
            "per_category": timing_per_cat,
        },
        "artifacts": {
            "dev_results_json": "experiments/exp5_fw_bank_diagnosis/dev_results.json",
            "dev_per_image_scores_csv": "experiments/exp5_fw_bank_diagnosis/dev_per_image_scores.csv",
            "argmax_locations_csv": "experiments/exp5_fw_bank_diagnosis/argmax_locations.csv",
            "argmax_summary_json": "experiments/exp5_fw_bank_diagnosis/argmax_summary.json",
        },
    }
    with (OUT_DIR / "dev_results.json").open("w", encoding="utf-8") as f:
        json.dump(dev_results, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")

    print(f"\n[{finished_iso}] === EXP5 TASKS 1 & 2 COMPLETE in {total_seconds:.2f}s ===", flush=True)
    print(
        f"Exp4 parity check: compared={len(exp4_diffs)}, "
        f"max_abs_diff={max(exp4_diffs) if exp4_diffs else 'N/A'}",
        flush=True,
    )
    print(
        f"Holdout_421 macro normal edge argmax rate={holdout_edge_summary['macro_normal_edge_rate']:.4f}, "
        f"anomaly={holdout_edge_summary['macro_anomaly_edge_rate']:.4f}",
        flush=True,
    )
    print(
        f"Dev_182 Macro (Online Four-Window M0 + Agg-2 K=256): "
        f"AUROC={dev_macro_fw['image_auroc']:.4f}, "
        f"FPR@TPR=1.0={dev_macro_fw['fpr_at_tpr1_float']:.4f}, "
        f"Margin={dev_macro_fw['margin']:+.4f}, "
        f"Normal Max={dev_macro_fw['normal_max']:.4f}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Exp5 Phase 0 Diagnosis (Task 1 & Task 2)")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test (2 images/category)")
    parser.add_argument("--backend", choices=["auto", "onnx", "pytorch"], default=None)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--no-verify-sha", action="store_true")
    args = parser.parse_args()

    holdout_payload = json.loads(HOLDOUT_SPLIT_PATH.read_text(encoding="utf-8"))
    dev_payload = json.loads(DEV_SPLIT_PATH.read_text(encoding="utf-8"))
    h_rows, d_rows = validate_splits(holdout_payload, dev_payload)
    data_root = resolve_data_root(holdout_payload, args.data_root)

    if args.smoke:
        return run_smoke(h_rows, d_rows, data_root, args.backend)

    run_full(h_rows, d_rows, data_root, args.backend, verify_sha=not args.no_verify_sha)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
