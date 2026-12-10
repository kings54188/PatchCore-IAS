#!/usr/bin/env python3
"""E12 Step 4: Statistical analysis & stratified paired bootstrap (B=2000) for the 5-tier scaling curve.

Bootstrap specification (exact same method & seed formula as E5/E8):
- Stratified paired image-level bootstrap (normal/anomaly stratified resampling with replacement)
- B = 2000 draws
- Seed formula per category: 20461207 + cat_idx * 1009
  where cat_idx follows canonical CATEGORIES = (metal_nut=0, screw=1, cable=2, transistor=3, grid=4).
- Same weight matrix W is shared across all 5 tiers (20%/40%/60%/80%/100%) and both modes
  (center224 M0' and four_window_agg2 Bc(4)') within each split & category.

Outputs:
- experiments/exp13_scaling_curve/e12_scaling_summary.json
- experiments/exp13_scaling_curve/e12_macro_summary.csv
- experiments/exp13_scaling_curve/e12_per_category_summary.csv
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
APP_SRC = REPO_ROOT / "app" / "src"
EXP4_DIR = REPO_ROOT / "experiments" / "exp4_online_fourwindow_holdout"
EXP9_DIR = REPO_ROOT / "experiments" / "exp9_tables_unify"

for _p in (APP_SRC, EXP4_DIR, EXP9_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adrepro.m0_bank import sha256_file  # noqa: E402
from adrepro.system_inference import CATEGORIES  # noqa: E402
from run_exp4 import compute_image_metrics  # noqa: E402
from run_exp9_tables_unify import (  # noqa: E402
    fast_weighted_auroc_batch,
    stratified_bootstrap_weights,
)

TIER_IDS = ("tier_20", "tier_40", "tier_60", "tier_80", "tier_100")
TIER_PCT = {"tier_20": 20, "tier_40": 40, "tier_60": 60, "tier_80": 80, "tier_100": 100}
MODES = ("center224", "four_window_agg2")

# Key paired comparisons (a - b)
TIER_COMPARISONS = (
    ("40_minus_20", "tier_40", "tier_20"),
    ("60_minus_40", "tier_60", "tier_40"),
    ("80_minus_60", "tier_80", "tier_60"),
    ("100_minus_80", "tier_100", "tier_80"),
    ("80_minus_20", "tier_80", "tier_20"),
    ("100_minus_20", "tier_100", "tier_20"),
)

BOOT_B = 2000
BOOT_BASE_SEED = 20461207
BOOT_STRIDE = 1009


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def classify_ci(lo: float, hi: float) -> str:
    if hi < 0.0:
        return "sig_negative"
    if lo > 0.0:
        return "sig_positive"
    return "covers_zero"


def summarize_boot_vec(point: float, vec: np.ndarray) -> dict:
    finite = vec[np.isfinite(vec)]
    lo = float(np.quantile(finite, 0.025))
    hi = float(np.quantile(finite, 0.975))
    return {
        "point": float(point),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "boot_mean": float(np.mean(finite)),
        "boot_std": float(np.std(finite, ddof=1)),
        "n_valid": int(finite.size),
    }


def summarize_paired_diff(point_a: float, point_b: float, boot_a: np.ndarray, boot_b: np.ndarray) -> dict:
    diff = boot_a - boot_b
    finite = diff[np.isfinite(diff)]
    lo = float(np.quantile(finite, 0.025))
    hi = float(np.quantile(finite, 0.975))
    return {
        "a": float(point_a),
        "b": float(point_b),
        "diff": float(point_a - point_b),
        "ci95_lo": lo,
        "ci95_hi": hi,
        "boot_mean": float(np.mean(finite)),
        "boot_std": float(np.std(finite, ddof=1)),
        "ci_status": classify_ci(lo, hi),
        "n_valid": int(finite.size),
    }


def load_csv_by_cat(csv_path: Path) -> dict[str, list[dict]]:
    by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by_cat[r["category"]].append(r)
    for c in CATEGORIES:
        by_cat[c].sort(key=lambda x: x["image_id"])
    return by_cat


def analyze_split(split_name: str, build_sum: dict) -> tuple[dict, list[dict], list[dict]]:
    stem = "dev182" if split_name == "dev_182" else "holdout421"
    cache_root = OUT_DIR / ".eval_cache" / split_name

    tier_rows: dict[str, dict[str, list[dict]]] = {}
    for tid in TIER_IDS:
        p = OUT_DIR / f"per_image_scores_{tid}_{stem}.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Missing per-image CSV: {p}")
        tier_rows[tid] = load_csv_by_cat(p)

    # Verify alignment & build shared stratified bootstrap weight matrices per category
    labels_by_cat: dict[str, np.ndarray] = {}
    weights_by_cat: dict[str, np.ndarray] = {}
    seeds_by_cat: dict[str, int] = {}

    for cat_idx, cat in enumerate(CATEGORIES):
        ref_ids = [r["image_id"] for r in tier_rows["tier_80"][cat]]
        ref_lbls = [int(r["label"]) for r in tier_rows["tier_80"][cat]]
        for tid in TIER_IDS:
            ids = [r["image_id"] for r in tier_rows[tid][cat]]
            lbls = [int(r["label"]) for r in tier_rows[tid][cat]]
            if ids != ref_ids or lbls != ref_lbls:
                raise RuntimeError(f"Alignment mismatch in {split_name}/{cat}/{tid}")
        y = np.asarray(ref_lbls, dtype=int)
        labels_by_cat[cat] = y
        seed = BOOT_BASE_SEED + cat_idx * BOOT_STRIDE
        seeds_by_cat[cat] = seed
        rng = np.random.default_rng(seed)
        weights_by_cat[cat] = stratified_bootstrap_weights(y, n_boot=BOOT_B, rng=rng)

    boot_auroc: dict[str, dict[str, dict[str, np.ndarray]]] = {
        tid: {m: {} for m in MODES} for tid in TIER_IDS
    }
    point_auroc: dict[str, dict[str, dict[str, float]]] = {
        tid: {m: {} for m in MODES} for tid in TIER_IDS
    }

    per_tier_out: dict[str, dict] = {}
    macro_csv_rows: list[dict] = []
    per_cat_csv_rows: list[dict] = []

    for tid in TIER_IDS:
        per_cat: dict[str, dict] = {}
        for cat in CATEGORIES:
            rows = tier_rows[tid][cat]
            y = labels_by_cat[cat]
            W = weights_by_cat[cat]
            w_full = np.ones((1, y.size), dtype=np.float64)

            c_scores = np.array([float(r["center224_score"]) for r in rows], dtype=np.float64)
            fw_scores = np.array([float(r["fw_agg2_k256_score"]) for r in rows], dtype=np.float64)

            c_img = compute_image_metrics(y.tolist(), c_scores.tolist())
            fw_img = compute_image_metrics(y.tolist(), fw_scores.tolist())

            # Verify fast_weighted_auroc_batch matches sklearn to < 1e-12
            c_full = float(fast_weighted_auroc_batch(y, c_scores, w_full)[0])
            fw_full = float(fast_weighted_auroc_batch(y, fw_scores, w_full)[0])
            if abs(c_full - c_img["image_auroc"]) > 1e-12:
                raise AssertionError(f"AUROC check failed {split_name}/{tid}/{cat}/center: {c_full} vs {c_img['image_auroc']}")
            if abs(fw_full - fw_img["image_auroc"]) > 1e-12:
                raise AssertionError(f"AUROC check failed {split_name}/{tid}/{cat}/fw: {fw_full} vs {fw_img['image_auroc']}")

            c_boot = fast_weighted_auroc_batch(y, c_scores, W)
            fw_boot = fast_weighted_auroc_batch(y, fw_scores, W)

            boot_auroc[tid]["center224"][cat] = c_boot
            boot_auroc[tid]["four_window_agg2"][cat] = fw_boot
            point_auroc[tid]["center224"][cat] = c_img["image_auroc"]
            point_auroc[tid]["four_window_agg2"][cat] = fw_img["image_auroc"]

            # Load cached pixel metrics (AU-PRO@0.30 & Pixel AP)
            c_cache = json.loads((cache_root / tid / f"{cat}.json").read_text("utf-8"))
            b_m0 = build_sum["tiers"][tid][cat]["m0prime"]
            b_bc = build_sum["tiers"][tid][cat]["bc4prime"]

            per_cat[cat] = {
                "n_images": int(y.size),
                "n_normal": int(np.sum(y == 0)),
                "n_anomaly": int(np.sum(y == 1)),
                "train_build_images": int(b_m0["build_train_images"]),
                "bank_vectors": int(b_m0["bank_vectors"]),
                "center224": {
                    **c_img,
                    "auroc_ci95": summarize_boot_vec(c_img["image_auroc"], c_boot),
                    "full256_aupro_30": float(c_cache["center224"]["full256_aupro_30"]),
                    "center224_aupro_30": float(c_cache["center224"]["center224_aupro_30"]),
                    "full256_pixel_ap": float(c_cache["center224"]["full256_pixel_ap"]),
                    "center224_pixel_ap": float(c_cache["center224"]["center224_pixel_ap"]),
                    "bank_file_sha256": b_m0["bank_file_sha256"],
                },
                "four_window_agg2": {
                    **fw_img,
                    "auroc_ci95": summarize_boot_vec(fw_img["image_auroc"], fw_boot),
                    "full256_aupro_30": float(c_cache["four_window_agg2"]["full256_aupro_30"]),
                    "center224_aupro_30": float(c_cache["four_window_agg2"]["center224_aupro_30"]),
                    "full256_pixel_ap": float(c_cache["four_window_agg2"]["full256_pixel_ap"]),
                    "center224_pixel_ap": float(c_cache["four_window_agg2"]["center224_pixel_ap"]),
                    "bank_file_sha256": b_bc["bank_file_sha256"],
                },
                "fw_minus_center_auroc": summarize_paired_diff(
                    fw_img["image_auroc"], c_img["image_auroc"], fw_boot, c_boot
                ),
            }

            per_cat_csv_rows.append(
                {
                    "split": split_name,
                    "tier_id": tid,
                    "tier_pct": TIER_PCT[tid],
                    "category": cat,
                    "train_build_images": int(b_m0["build_train_images"]),
                    "bank_vectors": int(b_m0["bank_vectors"]),
                    "n_normal": int(np.sum(y == 0)),
                    "n_anomaly": int(np.sum(y == 1)),
                    "center_auroc": c_img["image_auroc"],
                    "center_auroc_ci_lo": per_cat[cat]["center224"]["auroc_ci95"]["ci95_lo"],
                    "center_auroc_ci_hi": per_cat[cat]["center224"]["auroc_ci95"]["ci95_hi"],
                    "center_fpr_at_tpr1": c_img["fpr_at_tpr1_float"],
                    "center_fp_at_tpr1": c_img["fpr_at_tpr1_count"]["fp"],
                    "center_margin": c_img["margin"],
                    "center_normal_max": c_img["normal_max"],
                    "center_full256_aupro30": per_cat[cat]["center224"]["full256_aupro_30"],
                    "center_ctr224_aupro30": per_cat[cat]["center224"]["center224_aupro_30"],
                    "fw_auroc": fw_img["image_auroc"],
                    "fw_auroc_ci_lo": per_cat[cat]["four_window_agg2"]["auroc_ci95"]["ci95_lo"],
                    "fw_auroc_ci_hi": per_cat[cat]["four_window_agg2"]["auroc_ci95"]["ci95_hi"],
                    "fw_fpr_at_tpr1": fw_img["fpr_at_tpr1_float"],
                    "fw_fp_at_tpr1": fw_img["fpr_at_tpr1_count"]["fp"],
                    "fw_margin": fw_img["margin"],
                    "fw_normal_max": fw_img["normal_max"],
                    "fw_full256_aupro30": per_cat[cat]["four_window_agg2"]["full256_aupro_30"],
                    "fw_ctr224_aupro30": per_cat[cat]["four_window_agg2"]["center224_aupro_30"],
                    "fw_minus_center_auroc": per_cat[cat]["fw_minus_center_auroc"]["diff"],
                    "fw_minus_center_ci_lo": per_cat[cat]["fw_minus_center_auroc"]["ci95_lo"],
                    "fw_minus_center_ci_hi": per_cat[cat]["fw_minus_center_auroc"]["ci95_hi"],
                }
            )

        # Macro averages for this tier
        macro_c_boot = np.mean([boot_auroc[tid]["center224"][c] for c in CATEGORIES], axis=0)
        macro_fw_boot = np.mean([boot_auroc[tid]["four_window_agg2"][c] for c in CATEGORIES], axis=0)
        macro_c_pt = float(np.mean([point_auroc[tid]["center224"][c] for c in CATEGORIES]))
        macro_fw_pt = float(np.mean([point_auroc[tid]["four_window_agg2"][c] for c in CATEGORIES]))

        macro_c = {
            "image_auroc": macro_c_pt,
            "auroc_ci95": summarize_boot_vec(macro_c_pt, macro_c_boot),
            "image_ap": float(np.mean([per_cat[c]["center224"]["image_ap"] for c in CATEGORIES])),
            "fpr_at_tpr1_float": float(np.mean([per_cat[c]["center224"]["fpr_at_tpr1_float"] for c in CATEGORIES])),
            "fpr_at_tpr1_pooled_fp": int(sum(per_cat[c]["center224"]["fpr_at_tpr1_count"]["fp"] for c in CATEGORIES)),
            "fpr_at_tpr1_pooled_n_norm": int(sum(per_cat[c]["center224"]["fpr_at_tpr1_count"]["n_norm"] for c in CATEGORIES)),
            "margin": float(np.mean([per_cat[c]["center224"]["margin"] for c in CATEGORIES])),
            "normal_max": float(np.mean([per_cat[c]["center224"]["normal_max"] for c in CATEGORIES])),
            "full256_aupro_30": float(np.mean([per_cat[c]["center224"]["full256_aupro_30"] for c in CATEGORIES])),
            "center224_aupro_30": float(np.mean([per_cat[c]["center224"]["center224_aupro_30"] for c in CATEGORIES])),
            "full256_pixel_ap": float(np.mean([per_cat[c]["center224"]["full256_pixel_ap"] for c in CATEGORIES])),
            "center224_pixel_ap": float(np.mean([per_cat[c]["center224"]["center224_pixel_ap"] for c in CATEGORIES])),
        }
        macro_fw = {
            "image_auroc": macro_fw_pt,
            "auroc_ci95": summarize_boot_vec(macro_fw_pt, macro_fw_boot),
            "image_ap": float(np.mean([per_cat[c]["four_window_agg2"]["image_ap"] for c in CATEGORIES])),
            "fpr_at_tpr1_float": float(np.mean([per_cat[c]["four_window_agg2"]["fpr_at_tpr1_float"] for c in CATEGORIES])),
            "fpr_at_tpr1_pooled_fp": int(sum(per_cat[c]["four_window_agg2"]["fpr_at_tpr1_count"]["fp"] for c in CATEGORIES)),
            "fpr_at_tpr1_pooled_n_norm": int(sum(per_cat[c]["four_window_agg2"]["fpr_at_tpr1_count"]["n_norm"] for c in CATEGORIES)),
            "margin": float(np.mean([per_cat[c]["four_window_agg2"]["margin"] for c in CATEGORIES])),
            "normal_max": float(np.mean([per_cat[c]["four_window_agg2"]["normal_max"] for c in CATEGORIES])),
            "full256_aupro_30": float(np.mean([per_cat[c]["four_window_agg2"]["full256_aupro_30"] for c in CATEGORIES])),
            "center224_aupro_30": float(np.mean([per_cat[c]["four_window_agg2"]["center224_aupro_30"] for c in CATEGORIES])),
            "full256_pixel_ap": float(np.mean([per_cat[c]["four_window_agg2"]["full256_pixel_ap"] for c in CATEGORIES])),
            "center224_pixel_ap": float(np.mean([per_cat[c]["four_window_agg2"]["center224_pixel_ap"] for c in CATEGORIES])),
        }
        fw_minus_c_macro = summarize_paired_diff(macro_fw_pt, macro_c_pt, macro_fw_boot, macro_c_boot)

        per_tier_out[tid] = {
            "tier_id": tid,
            "tier_pct": TIER_PCT[tid],
            "total_train_build_images": int(sum(per_cat[c]["train_build_images"] for c in CATEGORIES)),
            "total_bank_vectors": int(sum(per_cat[c]["bank_vectors"] for c in CATEGORIES)),
            "macro": {
                "center224": macro_c,
                "four_window_agg2": macro_fw,
                "fw_minus_center_auroc": fw_minus_c_macro,
            },
            "per_category": per_cat,
        }

        macro_csv_rows.append(
            {
                "split": split_name,
                "tier_id": tid,
                "tier_pct": TIER_PCT[tid],
                "total_train_build_images": per_tier_out[tid]["total_train_build_images"],
                "total_bank_vectors": per_tier_out[tid]["total_bank_vectors"],
                "center_auroc": macro_c["image_auroc"],
                "center_auroc_ci_lo": macro_c["auroc_ci95"]["ci95_lo"],
                "center_auroc_ci_hi": macro_c["auroc_ci95"]["ci95_hi"],
                "center_fpr_at_tpr1": macro_c["fpr_at_tpr1_float"],
                "center_full256_aupro30": macro_c["full256_aupro_30"],
                "center_ctr224_aupro30": macro_c["center224_aupro_30"],
                "fw_auroc": macro_fw["image_auroc"],
                "fw_auroc_ci_lo": macro_fw["auroc_ci95"]["ci95_lo"],
                "fw_auroc_ci_hi": macro_fw["auroc_ci95"]["ci95_hi"],
                "fw_fpr_at_tpr1": macro_fw["fpr_at_tpr1_float"],
                "fw_full256_aupro30": macro_fw["full256_aupro_30"],
                "fw_ctr224_aupro30": macro_fw["center224_aupro_30"],
                "fw_minus_center_auroc": fw_minus_c_macro["diff"],
                "fw_minus_center_ci_lo": fw_minus_c_macro["ci95_lo"],
                "fw_minus_center_ci_hi": fw_minus_c_macro["ci95_hi"],
            }
        )

    # Paired bootstrap AUROC differences between tiers (adjacent + 80% vs 100% + full span)
    paired_diffs: dict[str, dict] = {}
    for cmp_name, tid_a, tid_b in TIER_COMPARISONS:
        cmp_rec: dict[str, dict] = {}
        for mode in MODES:
            cat_diffs: dict[str, dict] = {}
            for cat in CATEGORIES:
                cat_diffs[cat] = summarize_paired_diff(
                    point_auroc[tid_a][mode][cat],
                    point_auroc[tid_b][mode][cat],
                    boot_auroc[tid_a][mode][cat],
                    boot_auroc[tid_b][mode][cat],
                )
            macro_a_pt = float(np.mean([point_auroc[tid_a][mode][c] for c in CATEGORIES]))
            macro_b_pt = float(np.mean([point_auroc[tid_b][mode][c] for c in CATEGORIES]))
            macro_a_boot = np.mean([boot_auroc[tid_a][mode][c] for c in CATEGORIES], axis=0)
            macro_b_boot = np.mean([boot_auroc[tid_b][mode][c] for c in CATEGORIES], axis=0)
            cmp_rec[mode] = {
                "macro": summarize_paired_diff(macro_a_pt, macro_b_pt, macro_a_boot, macro_b_boot),
                "per_category": cat_diffs,
            }
        paired_diffs[cmp_name] = {
            "tier_a": tid_a,
            "tier_b": tid_b,
            "label": f"{TIER_PCT[tid_a]}% - {TIER_PCT[tid_b]}%",
            **cmp_rec,
        }

    split_summary = {
        "split_name": split_name,
        "n_total": int(sum(labels_by_cat[c].size for c in CATEGORIES)),
        "n_normal": int(sum(int(np.sum(labels_by_cat[c] == 0)) for c in CATEGORIES)),
        "n_anomaly": int(sum(int(np.sum(labels_by_cat[c] == 1)) for c in CATEGORIES)),
        "bootstrap": {
            "method": "stratified_paired_image_level_bootstrap",
            "n_boot": BOOT_B,
            "seed_formula": "20461207 + cat_idx * 1009",
            "cat_idx_map": {c: i for i, c in enumerate(CATEGORIES)},
            "per_category_seeds": seeds_by_cat,
        },
        "tiers": per_tier_out,
        "paired_auroc_diffs": paired_diffs,
    }
    return split_summary, macro_csv_rows, per_cat_csv_rows


def write_dict_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    build_sum = json.loads((OUT_DIR / "build_summary.json").read_text("utf-8"))
    split_manifest = json.loads((OUT_DIR / "split_lists_nested.json").read_text("utf-8"))
    parity_dev = json.loads((OUT_DIR / "parity_check_tier80_dev182.json").read_text("utf-8"))
    parity_ho = json.loads((OUT_DIR / "parity_check_tier80_holdout421.json").read_text("utf-8"))

    dev_sum, dev_macro_rows, dev_cat_rows = analyze_split("dev_182", build_sum)
    ho_sum, ho_macro_rows, ho_cat_rows = analyze_split("holdout_421", build_sum)

    # Compact split manifest summary (with file list SHA-256 + counts; full lists live in split_lists_nested.json)
    split_digest = {
        "split_lists_path": "experiments/exp13_scaling_curve/split_lists_nested.json",
        "split_lists_sha256": sha256_file(OUT_DIR / "split_lists_nested.json"),
        "seed": split_manifest["seed"],
        "exp8_split_lists_sha256": split_manifest["exp8_split_lists_sha256"],
        "all_tier80_match_exp8": split_manifest["all_tier80_match_exp8"],
        "all_strictly_nested": split_manifest["all_strictly_nested"],
        "tier_totals": split_manifest["tier_totals"],
        "per_category": {
            cat: {
                "total_train_good": split_manifest["categories"][cat]["total_train_good"],
                "tiers": {
                    tid: {
                        "build_count": split_manifest["categories"][cat]["tiers"][tid]["build_count"],
                        "actual_fraction": split_manifest["categories"][cat]["tiers"][tid]["actual_fraction"],
                        "file_list_sha256": split_manifest["categories"][cat]["tiers"][tid]["file_list_sha256"],
                        "image_content_manifest_sha256": split_manifest["categories"][cat]["tiers"][tid]["image_content_manifest_sha256"],
                    }
                    for tid in TIER_IDS
                },
            }
            for cat in CATEGORIES
        },
    }

    summary = {
        "schema": "exp13-e12-scaling-curve-summary-v1",
        "generated_at": now_iso(),
        "categories": list(CATEGORIES),
        "tiers": list(TIER_IDS),
        "protocol": {
            "backend": "onnx_cpu_fp32_legacy_bn",
            "d1_geometry": "256_bilinear_to_224",
            "four_window_agg": "Agg-2 (K=256)",
            "threshold_calibration": False,
            "coreset_seed": 0,
            "split_seed": 42,
            "delivered_coreset_ratios": build_sum["delivered_coreset_ratios"],
        },
        "nested_split_manifest": split_digest,
        "bank_build_record": {
            "build_summary_path": "experiments/exp13_scaling_curve/build_summary.json",
            "build_summary_sha256": sha256_file(OUT_DIR / "build_summary.json"),
            "all_50_banks_complete": build_sum["all_50_banks_complete"],
            "gate80_check": build_sum["gate80_check"],
            "tier_totals": build_sum["tier_totals"],
            "tiers": build_sum["tiers"],
        },
        "parity_checks_vs_exp10": {
            "dev_182": parity_dev,
            "holdout_421": parity_ho,
        },
        "dev_182": dev_sum,
        "holdout_421": ho_sum,
    }

    out_json = OUT_DIR / "e12_scaling_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_dict_csv(OUT_DIR / "e12_macro_summary.csv", dev_macro_rows + ho_macro_rows)
    write_dict_csv(OUT_DIR / "e12_per_category_summary.csv", dev_cat_rows + ho_cat_rows)

    print(f"[{now_iso()}] Wrote {out_json.name}, e12_macro_summary.csv, e12_per_category_summary.csv")
    for sname, sdata in (("dev_182", dev_sum), ("holdout_421", ho_sum)):
        print(f"\n=== {sname} Macro AUROC & FPR@TPR=1.0 ===")
        for tid in TIER_IDS:
            mc = sdata["tiers"][tid]["macro"]["center224"]
            mf = sdata["tiers"][tid]["macro"]["four_window_agg2"]
            n_img = sdata["tiers"][tid]["total_train_build_images"]
            n_vec = sdata["tiers"][tid]["total_bank_vectors"]
            print(
                f"  {tid:8s} ({n_img:4d} imgs, {n_vec:6d} vecs) | "
                f"C AUROC={mc['image_auroc']:.4f} FPR@1={mc['fpr_at_tpr1_float']:.4f} | "
                f"FW AUROC={mf['image_auroc']:.4f} FPR@1={mf['fpr_at_tpr1_float']:.4f}"
            )
        print(f"  Paired diffs ({sname}):")
        for cmp_name, _, _ in TIER_COMPARISONS:
            dc = sdata["paired_auroc_diffs"][cmp_name]["center224"]["macro"]
            df = sdata["paired_auroc_diffs"][cmp_name]["four_window_agg2"]["macro"]
            print(
                f"    {cmp_name:14s} | "
                f"C: {dc['diff']:+.4f} [{dc['ci95_lo']:+.4f}, {dc['ci95_hi']:+.4f}] ({dc['ci_status']}) | "
                f"FW: {df['diff']:+.4f} [{df['ci95_lo']:+.4f}, {df['ci95_hi']:+.4f}] ({df['ci_status']})"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
