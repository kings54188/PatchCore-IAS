#!/usr/bin/env python3
"""E12 Step 3: Evaluate all 5 nested scaling tiers (20%/40%/60%/80%/100%) x 2 modes (M0'/Bc(4)')
on dev_182 or holdout_421 (threshold-free metrics: Image AUROC, FPR@TPR=1.0, plus Full256/Ctr224 AU-PRO).

Exact protocol parity with exp10 / exp16 / exp19:
- Frozen ONNX Legacy-BN backbone (CPU FP32), D1 (256->224), four-window Agg-2 (K=256).
- Test image features are extracted ONCE per (category, mode) using 4 parallel workers
  (intra_op_num_threads=1, verified bit-equal 0.0 vs 4-thread ORT), then scored against all 5 tiers' banks
  via exact PatchCore NearestNeighbourScorer(FaissNN(False, 1)) + RescaleSegmentor.
- Automatic parity verification: tier_80 per-image scores are compared against
  experiments/exp10_m0prime_e1e2/{dev182,holdout421}_per_image_scores.csv across ALL images and all 5 score columns.
- NEVER writes outside experiments/exp13_scaling_curve/.
- Caller MUST run scripts/log_holdout_access.py before invoking --split holdout_421.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
VENDOR_SRC = APP_ROOT / "third_party" / "patchcore-inspection" / "src"
EXP4_DIR = REPO_ROOT / "experiments" / "exp4_online_fourwindow_holdout"
EXP9_DIR = REPO_ROOT / "experiments" / "exp9_tables_unify"
EXP10_DIR = REPO_ROOT / "experiments" / "exp10_m0prime_e1e2"

for _p in (APP_SRC, VENDOR_SRC, EXP4_DIR, EXP9_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adrepro.domains import d1_image, d1_mask  # noqa: E402
from adrepro.m0_bank import load_bank, sha256_file  # noqa: E402
from adrepro.patchcore_d1 import PREPROCESS, d1_tensor  # noqa: E402
from adrepro.system_inference import (  # noqa: E402
    AGG2_TOP_K,
    CATEGORIES,
    ONNX_MODEL_PATH,
    TILES_C,
    fuse_four_window_maps,
    topk_mean,
)
from patchcore.common import (  # noqa: E402
    Aggregator,
    FaissNN,
    NearestNeighbourScorer,
    Preprocessing,
    RescaleSegmentor,
)
from patchcore.patchcore import PatchMaker  # noqa: E402
from run_exp4 import (  # noqa: E402
    compute_image_metrics,
    compute_pixel_domain_metrics,
    orig_center_slice,
)
from run_exp9_tables_unify import mask_256  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "datasets-mvtec"
BANKS_ROOT = OUT_DIR / "banks"
BUILD_SUMMARY_PATH = OUT_DIR / "build_summary.json"
EVAL_CACHE_ROOT = OUT_DIR / ".eval_cache"
FROZEN_CONFIG_PATH = REPO_ROOT / "results" / "final" / "frozen_config.json"

TIER_IDS = ("tier_20", "tier_40", "tier_60", "tier_80", "tier_100")

CSV_COLUMNS = [
    "image_id",
    "category",
    "label",
    "defect_type",
    "center224_score",
    "fw_agg2_k256_score",
    "fw_agg0_score",
    "fw_agg1_score",
    "fw_agg2_k64_score",
    "gt_pixels_256",
    "center_gt_pixels_256",
    "border_gt_pixels_256",
    "border_ratio_256",
    "gt_pixels_orig",
    "center_gt_pixels_orig",
    "border_gt_pixels_orig",
    "border_ratio_orig",
]

# Worker globals for test image ONNX feature extraction
_W_SESS = None
_W_PM = None
_W_PRE = None
_W_AGG = None


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _init_eval_extract_worker() -> None:
    global _W_SESS, _W_PM, _W_PRE, _W_AGG
    import onnxruntime as ort

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _W_SESS = ort.InferenceSession(str(ONNX_MODEL_PATH), sess_options=so, providers=["CPUExecutionProvider"])
    _W_PM = PatchMaker(3, stride=1)
    _W_PRE = Preprocessing([512, 1024], 1024).eval()
    _W_AGG = Aggregator(target_dim=1024).eval()


def _extract_tile_feat_d1(crop_224: Image.Image) -> np.ndarray:
    tensor = d1_tensor(crop_224, PREPROCESS)
    l2_np, l3_np = _W_SESS.run(["layer2", "layer3"], {"input": tensor.numpy()})
    feats = [torch.from_numpy(l2_np), torch.from_numpy(l3_np)]
    with torch.no_grad():
        patched = [_W_PM.patchify(x, return_spatial_info=True) for x in feats]
        patch_shapes = [x[1] for x in patched]
        features = [x[0] for x in patched]
        ref_num_patches = patch_shapes[0]
        for i in range(1, len(features)):
            _f = features[i]
            pd = patch_shapes[i]
            _f = _f.reshape(_f.shape[0], pd[0], pd[1], *_f.shape[2:])
            _f = _f.permute(0, -3, -2, -1, 1, 2)
            perm_base = _f.shape
            _f = _f.reshape(-1, *_f.shape[-2:])
            _f = F.interpolate(
                _f.unsqueeze(1),
                size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear",
                align_corners=False,
            )
            _f = _f.squeeze(1).reshape(*perm_base[:-2], ref_num_patches[0], ref_num_patches[1])
            _f = _f.permute(0, -2, -1, 1, 2, 3)
            _f = _f.reshape(len(_f), -1, *_f.shape[-3:])
            features[i] = _f
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]
        features = _W_PRE(features)
        features = _W_AGG(features)
        feat_np = features.detach().cpu().numpy()
    if feat_np.shape != (784, 1024) or not np.isfinite(feat_np).all():
        raise ValueError(f"Unexpected test tile feature shape/values: {feat_np.shape}")
    return feat_np


def _extract_test_image_worker(task: dict) -> dict:
    img_path = Path(task["img_path"])
    mask_path = Path(task["mask_path"]) if task["mask_path"] else None
    lbl = int(task["label"])

    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        orig_w, orig_h = rgb.size
        crop_c = d1_image(rgb)
        feat_c = _extract_tile_feat_d1(crop_c)

        canvas = rgb.resize((256, 256), Image.Resampling.BILINEAR)
        feat_fw = np.empty((4, 784, 1024), dtype=np.float32)
        for ti, (x, y) in enumerate(TILES_C):
            tile = canvas.crop((x, y, x + 224, y + 224))
            feat_fw[ti] = _extract_tile_feat_d1(tile)

    ys_sl, xs_sl = orig_center_slice(orig_w, orig_h)
    if lbl == 1 and mask_path is not None:
        with Image.open(mask_path) as m_im:
            gt_o = np.asarray(m_im.convert("L")) > 0
            gt_256 = mask_256(m_im)
            gt_224 = gt_256[16:240, 16:240]
            gt_d1 = d1_mask(m_im)
            if not np.array_equal(gt_224, gt_d1):
                raise AssertionError(f"mask_256[16:240]^2 != d1_mask for {task['category']}/{task['image_id']}")
        tot_256 = int(gt_256.sum())
        cen_256 = int(gt_224.sum())
        bor_256 = tot_256 - cen_256
        br_256 = float(bor_256 / tot_256) if tot_256 > 0 else 0.0

        tot_o = int(gt_o.sum())
        cen_o = int(gt_o[ys_sl, xs_sl].sum())
        bor_o = tot_o - cen_o
        br_o = float(bor_o / tot_o) if tot_o > 0 else 0.0
    else:
        gt_256 = np.zeros((256, 256), dtype=bool)
        gt_224 = np.zeros((224, 224), dtype=bool)
        tot_256 = cen_256 = bor_256 = tot_o = cen_o = bor_o = 0
        br_256 = br_o = 0.0

    return {
        "idx": int(task["idx"]),
        "image_id": task["image_id"],
        "category": task["category"],
        "label": lbl,
        "defect_type": task["defect_type"],
        "feat_c": feat_c,
        "feat_fw": feat_fw,
        "gt_256": gt_256,
        "gt_224": gt_224,
        "gt_stats": {
            "gt_pixels_256": tot_256,
            "center_gt_pixels_256": cen_256,
            "border_gt_pixels_256": bor_256,
            "border_ratio_256": br_256,
            "gt_pixels_orig": tot_o,
            "center_gt_pixels_orig": cen_o,
            "border_gt_pixels_orig": bor_o,
            "border_ratio_orig": br_o,
        },
    }


def score_tile_features(
    scorer: NearestNeighbourScorer,
    segmentor: RescaleSegmentor,
    feat_np: np.ndarray,
) -> tuple[float, np.ndarray]:
    scores, distances, indices = scorer.predict([feat_np])
    distances = np.asarray(distances)
    indices = np.asarray(indices)
    scores = np.asarray(scores)
    if distances.shape != (784, 1) or indices.shape != (784, 1) or scores.size != 784:
        raise ValueError(f"Unexpected scorer output shapes: {distances.shape}, {indices.shape}, {scores.shape}")
    grid = scores.reshape(28, 28)
    smoothed = np.asarray(segmentor.convert_to_segmentation(grid[None])[0], dtype=np.float32)
    if (indices < 0).any() or not np.isfinite(grid).all() or not np.isfinite(smoothed).all():
        raise ValueError("Nonfinite or invalid FAISS scorer output")
    return float(grid.max()), smoothed


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def verify_tier80_parity(split_name: str, tier80_rows: list[dict]) -> dict:
    """Verify tier_80 per-image scores match exp10_m0prime_e1e2 CSV to <= 1e-6 (expect 0.0)."""
    stem = "dev182" if split_name == "dev_182" else "holdout421"
    ref_csv = EXP10_DIR / f"{stem}_per_image_scores.csv"
    ref_map: dict[tuple[str, str], dict] = {}
    with ref_csv.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ref_map[(r["category"], r["image_id"])] = r

    if len(tier80_rows) != len(ref_map):
        raise RuntimeError(f"Parity row count mismatch: {len(tier80_rows)} != {len(ref_map)}")

    score_cols = (
        "center224_score",
        "fw_agg2_k256_score",
        "fw_agg0_score",
        "fw_agg1_score",
        "fw_agg2_k64_score",
    )
    max_diffs = {col: 0.0 for col in score_cols}
    for row in tier80_rows:
        ref = ref_map[(row["category"], row["image_id"])]
        if int(row["label"]) != int(ref["label"]):
            raise RuntimeError(f"Parity label mismatch for {row['category']}/{row['image_id']}")
        for col in score_cols:
            d = abs(float(row[col]) - float(ref[col]))
            if d > max_diffs[col]:
                max_diffs[col] = d

    overall_max = max(max_diffs.values())
    passed = overall_max <= 1e-6
    report = {
        "checked_at": now_iso(),
        "split": split_name,
        "n_images": len(tier80_rows),
        "ref_csv": ref_csv.relative_to(REPO_ROOT).as_posix(),
        "max_abs_diff_by_col": max_diffs,
        "overall_max_abs_diff": overall_max,
        "pass_1e-6": passed,
    }
    out_p = OUT_DIR / f"parity_check_tier80_{stem}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{now_iso()}] TIER_80 PARITY CHECK ({split_name}, {len(tier80_rows)} imgs vs exp10): "
        f"overall_max_abs_diff={overall_max:.3e} PASS={passed}",
        flush=True,
    )
    if not passed:
        raise RuntimeError(f"Tier-80 parity check FAILED on {split_name}: {report}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=("dev_182", "holdout_421"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    stem = "dev182" if args.split == "dev_182" else "holdout421"

    # Pre-flight verification
    build_sum = json.loads(BUILD_SUMMARY_PATH.read_text("utf-8"))
    if not build_sum.get("all_50_banks_complete") or not build_sum.get("gate80_check", {}).get("passed"):
        raise RuntimeError("Cannot evaluate before all 50 banks are built and gate80 has passed!")

    frozen_cfg = json.loads(FROZEN_CONFIG_PATH.read_text("utf-8"))
    split_key = "dev_split" if args.split == "dev_182" else "holdout_split"
    split_path = REPO_ROOT / frozen_cfg["data_splits"][f"{split_key}_path"]
    if sha256_file(split_path) != frozen_cfg["data_splits"][f"{split_key}_sha256"]:
        raise RuntimeError(f"Split SHA-256 mismatch for {split_path}")

    split_raw = json.loads(split_path.read_text("utf-8"))
    all_rows = split_raw["rows"] if isinstance(split_raw, dict) else split_raw

    split_cache = EVAL_CACHE_ROOT / args.split
    split_cache.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)
    segmentor = RescaleSegmentor(device=torch.device("cpu"), target_size=(224, 224))

    for cat in CATEGORIES:
        cat_rows = sorted([r for r in all_rows if r["category"] == cat], key=lambda x: x["image"])
        n_cat = len(cat_rows)

        todo_tiers = []
        for tid in TIER_IDS:
            c_json = split_cache / tid / f"{cat}.json"
            c_csv = split_cache / tid / f"{cat}.csv"
            exp_c_sha = build_sum["tiers"][tid][cat]["m0prime"]["bank_file_sha256"]
            exp_fw_sha = build_sum["tiers"][tid][cat]["bc4prime"]["bank_file_sha256"]
            if args.resume and c_json.is_file() and c_csv.is_file():
                meta = json.loads(c_json.read_text("utf-8"))
                if (
                    meta.get("complete") is True
                    and meta.get("n_images") == n_cat
                    and meta.get("bank_sha256", {}).get("m0prime") == exp_c_sha
                    and meta.get("bank_sha256", {}).get("bc4prime") == exp_fw_sha
                ):
                    print(
                        f"[{now_iso()}] [{args.split}][{cat:10s}][{tid:8s}] RESUME cached | "
                        f"AUROC C={meta['center224']['image_auroc']:.4f} FW={meta['four_window_agg2']['image_auroc']:.4f}",
                        flush=True,
                    )
                    continue
            todo_tiers.append(tid)

        if not todo_tiers:
            continue

        print(
            f"\n[{now_iso()}] === [{args.split}] Category [{cat}] ({n_cat} imgs) | "
            f"Extracting features once for {len(todo_tiers)} tiers (workers={args.workers}) ===",
            flush=True,
        )
        t_ext0 = time.perf_counter()
        tasks = []
        for i, r in enumerate(cat_rows):
            mask_p = ""
            if int(r["label"]) == 1 and r.get("mask"):
                mp = DATA_ROOT / cat / r["mask"]
                if not mp.is_file():
                    raise FileNotFoundError(f"Missing GT mask: {mp}")
                mask_p = str(mp)
            tasks.append(
                {
                    "idx": i,
                    "img_path": str(DATA_ROOT / cat / r["image"]),
                    "mask_path": mask_p,
                    "label": int(r["label"]),
                    "image_id": r["image"],
                    "category": cat,
                    "defect_type": r["defect_type"],
                }
            )

        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_eval_extract_worker) as ex:
            extracted = list(ex.map(_extract_test_image_worker, tasks, chunksize=4))
        extracted.sort(key=lambda d: d["idx"])
        ext_s = float(time.perf_counter() - t_ext0)
        print(f"[{now_iso()}] [{args.split}][{cat}] Extracted {n_cat} test imgs in {ext_s:.1f}s", flush=True)

        labels = [d["label"] for d in extracted]
        image_ids = [d["image_id"] for d in extracted]
        gts_256 = [d["gt_256"] for d in extracted]
        gts_224 = [d["gt_224"] for d in extracted]

        for tid in todo_tiers:
            t_tier0 = time.perf_counter()
            tier_dir = split_cache / tid
            tier_dir.mkdir(parents=True, exist_ok=True)

            # 1) Score center224 (M0')
            c_dir = BANKS_ROOT / tid / cat / "m0prime"
            c_id = json.loads((c_dir / "run_identity.json").read_text("utf-8"))
            c_bank, c_meta = load_bank(c_dir / "bank", c_id)
            exp_c_sha = build_sum["tiers"][tid][cat]["m0prime"]["bank_file_sha256"]
            if c_meta["bank_file_sha256"] != exp_c_sha:
                raise RuntimeError(f"M0' bank SHA mismatch for {tid}/{cat}")
            scorer_c = NearestNeighbourScorer(n_nearest_neighbours=1, nn_method=FaissNN(False, 1))
            scorer_c.fit([c_bank])
            del c_bank

            c_scores: list[float] = []
            std_maps_224: list[np.ndarray] = []
            for d in extracted:
                sc, sm = score_tile_features(scorer_c, segmentor, d["feat_c"])
                c_scores.append(sc)
                std_maps_224.append(sm)
            del scorer_c
            gc.collect()

            # 2) Score four-window (Bc(4)')
            fw_dir = BANKS_ROOT / tid / cat / "bc4prime"
            fw_id = json.loads((fw_dir / "run_identity.json").read_text("utf-8"))
            fw_bank, fw_meta = load_bank(fw_dir / "bank", fw_id)
            exp_fw_sha = build_sum["tiers"][tid][cat]["bc4prime"]["bank_file_sha256"]
            if fw_meta["bank_file_sha256"] != exp_fw_sha:
                raise RuntimeError(f"Bc(4)' bank SHA mismatch for {tid}/{cat}")
            scorer_fw = NearestNeighbourScorer(n_nearest_neighbours=1, nn_method=FaissNN(False, 1))
            scorer_fw.fit([fw_bank])
            del fw_bank

            fw_agg2_k256_scores: list[float] = []
            fw_agg0_scores: list[float] = []
            fw_agg1_scores: list[float] = []
            fw_agg2_k64_scores: list[float] = []
            fused_maps_256: list[np.ndarray] = []
            for d in extracted:
                tile_scores: list[float] = []
                smoothed_tiles: list[np.ndarray] = []
                for ti in range(4):
                    tsc, tsm = score_tile_features(scorer_fw, segmentor, d["feat_fw"][ti])
                    tile_scores.append(tsc)
                    smoothed_tiles.append(tsm)
                fused_256 = fuse_four_window_maps(smoothed_tiles)
                fw_agg2_k256_scores.append(float(topk_mean(fused_256, AGG2_TOP_K)))
                fw_agg0_scores.append(float(max(tile_scores)))
                fw_agg1_scores.append(float(fused_256.max()))
                fw_agg2_k64_scores.append(float(topk_mean(fused_256, 64)))
                fused_maps_256.append(fused_256)
            del scorer_fw
            gc.collect()

            # 3) Image-level threshold-free metrics
            c_img_m = compute_image_metrics(labels, c_scores)
            fw_img_m = compute_image_metrics(labels, fw_agg2_k256_scores)

            # 4) Pixel-level Full256 & Ctr224 AU-PRO@0.30 (exact exp10/exp19 formula)
            obs_min_224 = min(float(m.min()) for m in std_maps_224)
            fill_val_256 = np.float32(obs_min_224 - 1e-6)
            std_maps_full_256 = []
            for m224 in std_maps_224:
                arr = np.full((256, 256), fill_val_256, dtype=np.float32)
                arr[16:240, 16:240] = m224
                std_maps_full_256.append(arr)
            fw_maps_center_224 = [m[16:240, 16:240] for m in fused_maps_256]

            c_f256 = compute_pixel_domain_metrics(std_maps_full_256, gts_256, labels, image_ids, domain_name="full_256_padded")
            c_c224 = compute_pixel_domain_metrics(std_maps_224, gts_224, labels, image_ids, domain_name="center_224_16_240")
            fw_f256 = compute_pixel_domain_metrics(fused_maps_256, gts_256, labels, image_ids, domain_name="full_256")
            fw_c224 = compute_pixel_domain_metrics(fw_maps_center_224, gts_224, labels, image_ids, domain_name="center_224_16_240")

            per_rows = []
            for i, d in enumerate(extracted):
                per_rows.append(
                    {
                        "image_id": d["image_id"],
                        "category": cat,
                        "label": d["label"],
                        "defect_type": d["defect_type"],
                        "center224_score": c_scores[i],
                        "fw_agg2_k256_score": fw_agg2_k256_scores[i],
                        "fw_agg0_score": fw_agg0_scores[i],
                        "fw_agg1_score": fw_agg1_scores[i],
                        "fw_agg2_k64_score": fw_agg2_k64_scores[i],
                        **d["gt_stats"],
                    }
                )

            tier_s = float(time.perf_counter() - t_tier0)
            write_csv(tier_dir / f"{cat}.csv", per_rows)
            payload = {
                "complete": True,
                "split": args.split,
                "tier_id": tid,
                "category": cat,
                "n_images": n_cat,
                "n_normal": sum(1 for y in labels if y == 0),
                "n_anomaly": sum(1 for y in labels if y == 1),
                "evaluated_at": now_iso(),
                "score_and_metrics_seconds": tier_s,
                "bank_sha256": {
                    "m0prime": c_meta["bank_file_sha256"],
                    "bc4prime": fw_meta["bank_file_sha256"],
                },
                "bank_vectors": {
                    "m0prime": int(build_sum["tiers"][tid][cat]["m0prime"]["bank_vectors"]),
                    "bc4prime": int(build_sum["tiers"][tid][cat]["bc4prime"]["bank_vectors"]),
                },
                "center224": {
                    **c_img_m,
                    "full256_aupro_30": float(c_f256["aupro_30"]),
                    "center224_aupro_30": float(c_c224["aupro_30"]),
                    "full256_pixel_ap": float(c_f256["pixel_ap"]),
                    "center224_pixel_ap": float(c_c224["pixel_ap"]),
                },
                "four_window_agg2": {
                    **fw_img_m,
                    "full256_aupro_30": float(fw_f256["aupro_30"]),
                    "center224_aupro_30": float(fw_c224["aupro_30"]),
                    "full256_pixel_ap": float(fw_f256["pixel_ap"]),
                    "center224_pixel_ap": float(fw_c224["pixel_ap"]),
                },
            }
            (tier_dir / f"{cat}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(
                f"    [{now_iso()}] [{args.split}][{cat:10s}][{tid:8s}] "
                f"AUROC C={c_img_m['image_auroc']:.4f} FW={fw_img_m['image_auroc']:.4f} | "
                f"FPR@1 C={c_img_m['fpr_at_tpr1_float']:.4f} FW={fw_img_m['fpr_at_tpr1_float']:.4f} | "
                f"({tier_s:.1f}s)",
                flush=True,
            )

        del extracted
        gc.collect()

    # Assemble per-tier full CSVs across all 5 categories
    tier80_all_rows: list[dict] = []
    for tid in TIER_IDS:
        merged: list[dict] = []
        for cat in CATEGORIES:
            c_csv = split_cache / tid / f"{cat}.csv"
            with c_csv.open("r", encoding="utf-8", newline="") as f:
                merged.extend(list(csv.DictReader(f)))
        if len(merged) != len(all_rows):
            raise RuntimeError(f"Merged row count mismatch for {args.split}/{tid}: {len(merged)} != {len(all_rows)}")
        out_csv = OUT_DIR / f"per_image_scores_{tid}_{stem}.csv"
        write_csv(out_csv, merged)
        if tid == "tier_80":
            tier80_all_rows = merged
        print(f"[{now_iso()}] Wrote {out_csv.name} ({len(merged)} rows)", flush=True)

    # Mandatory parity check at tier_80 vs exp10
    verify_tier80_parity(args.split, tier80_all_rows)
    print(f"[{now_iso()}] Completed {args.split} evaluation in {time.perf_counter() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
