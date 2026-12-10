#!/usr/bin/env python3
"""E1 Step 2: Calibrate M0' center224 thresholds (t_p95, t_max) on the exact 249 held-out train/good images.

- Uses the identical 20% held-out calibration split (seed=42) as Bc(4)':
  experiments/exp8_pb_bank_thresholds/split_lists.json (249 normal images).
- Runs live online center224 inference via FullShotPredictor(..., protocol='center224', backend='onnx')
  after center delivery has been switched to app/artifacts/m0prime-centre/.
- Computes t_p95 = np.quantile(scores, 0.95) and t_max = np.max(scores), identical to four_window_agg2.
- Performs explicit manual linear-interpolation quantile verification on metal_nut (n=44).
- Updates ONLY top-level source, per-category bank_sha256, and center224 blocks in
  app/system/reference_thresholds.json; asserts four_window_agg2, recommended_protocol, and
  dev_normal_count are byte-for-byte identical.
- Verifies all 15 archived M0 files and all 15 live Bc(4)' files are unchanged.
"""
from __future__ import annotations

import copy
import csv
import gc
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
EXP8_DIR = REPO_ROOT / "experiments" / "exp8_pb_bank_thresholds"

if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from adrepro.m0_bank import sha256_file  # noqa: E402
from adrepro.system_inference import (  # noqa: E402
    CATEGORIES,
    M0PRIME_BANK_TYPE,
    M0PRIME_TARGET_VECTORS,
    PROTOCOL_CENTER,
    FullShotPredictor,
    resolve_backend,
)

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "datasets-mvtec"
MANIFEST_CSV = REPO_ROOT / "splits" / "train_val_only_manifest.csv"
SPLIT_LISTS_PATH = EXP8_DIR / "split_lists.json"
BUILD_SUMMARY_PATH = OUT_DIR / "build_summary.json"
REF_THRESHOLDS_PATH = APP_ROOT / "system" / "reference_thresholds.json"

ARTIFACTS_ROOT = APP_ROOT / "artifacts"
BC4_LIVE_DIR = ARTIFACTS_ROOT / "bc4-fourwindow"
M0_DIRS = (
    ARTIFACTS_ROOT / "m0-metal-nut-20261109-1045",
    ARTIFACTS_ROOT / "stage-d-20261109",
)

CALIB_CSV_PATH = OUT_DIR / "calibration_m0prime_per_image_scores.csv"
CALIB_SUMMARY_PATH = OUT_DIR / "calibration_summary.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def snapshot_tree_shas(roots: tuple[Path, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.is_symlink():
                raise ValueError(f"Unexpected symlink in frozen tree: {p}")
            if p.is_file():
                out[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
    return out


def load_train_sha_map() -> dict[tuple[str, str], str]:
    out: dict[tuple[str, str], str] = {}
    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "train":
                out[(r["category"], r["image"])] = r.get("image_sha256", "")
    return out


def write_json_atomic(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main() -> int:
    started_iso = now_iso()
    t0_all = time.perf_counter()
    backend = resolve_backend("onnx")

    m0_before = snapshot_tree_shas(M0_DIRS)
    bc4_before = snapshot_tree_shas((BC4_LIVE_DIR,))

    split_payload = json.loads(SPLIT_LISTS_PATH.read_text(encoding="utf-8"))
    build_summary = json.loads(BUILD_SUMMARY_PATH.read_text(encoding="utf-8"))
    expected_bank_shas = {c: build_summary["categories"][c]["bank_file_sha256"] for c in CATEGORIES}
    train_sha_map = load_train_sha_map()

    ref_before = json.loads(REF_THRESHOLDS_PATH.read_text(encoding="utf-8"))
    ref_before_sha = sha256_file(REF_THRESHOLDS_PATH)
    ref_after = copy.deepcopy(ref_before)
    ref_after["source"] = (
        "center224 uses 20% held-out train/good calibration split (seed=42, n=249) "
        "with 80%-trained M0' center224 banks; "
        "four_window_agg2 uses 20% held-out train/good calibration split (seed=42, n=249) "
        "with 80%-trained Bc(4) four-window pooled banks (holdout_421 excluded)"
    )

    calib_csv_rows: list[dict] = []
    calib_summary: dict[str, dict] = {}
    manual_check: dict = {}

    print(
        f"[{started_iso}] === Calibrating M0' center224 thresholds on 20% held-out train/good "
        f"(total={split_payload['totals']['calibration_count']} images, backend={backend}) ===",
        flush=True,
    )

    for cat in CATEGORIES:
        calib_relpaths = split_payload["categories"][cat]["calibration_relpaths"]
        predictor = FullShotPredictor(cat, backend=backend, protocol=PROTOCOL_CENTER)
        if predictor.bank_type != M0PRIME_BANK_TYPE:
            raise RuntimeError(f"Expected bank_type={M0PRIME_BANK_TYPE}, got {predictor.bank_type}")
        if predictor.bank_vectors != M0PRIME_TARGET_VECTORS[cat]:
            raise RuntimeError(f"Vector count mismatch for {cat}: {predictor.bank_vectors}")
        if predictor.bank_sha256 != expected_bank_shas[cat]:
            raise RuntimeError(
                f"Bank SHA mismatch for {cat}: runtime={predictor.bank_sha256} != build={expected_bank_shas[cat]}"
            )

        scores: list[float] = []
        paired: list[tuple[float, str]] = []
        wall_s = 0.0
        model_s = 0.0

        for rel in calib_relpaths:
            img_path = DATA_ROOT / cat / rel
            exp_img_sha = train_sha_map.get((cat, rel), "")
            if exp_img_sha and sha256_file(img_path) != exp_img_sha:
                raise ValueError(f"Calibration image SHA mismatch: {img_path}")
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                t0 = time.perf_counter()
                _, st = predictor.predict(rgb)
                wall_s += time.perf_counter() - t0
                model_s += float(st.get("model_seconds", 0.0))

            sc = float(st["image_score"])
            scores.append(sc)
            paired.append((sc, rel))
            calib_csv_rows.append(
                {
                    "image_id": rel,
                    "category": cat,
                    "label": 0,
                    "split_role": "train_good_holdout20_seed42",
                    "center224_score": sc,
                }
            )

        # Identical definition to four_window_agg2 (numpy default linear interpolation)
        new_t_p95 = float(np.quantile(scores, 0.95))
        new_t_max = float(np.max(scores))

        # Manual quantile spot-check on metal_nut (n=44)
        if cat == "metal_nut":
            paired_sorted = sorted(paired, key=lambda x: x[0])
            n = len(paired_sorted)
            pos = 0.95 * (n - 1)
            lo = int(np.floor(pos))
            hi = int(np.ceil(pos))
            frac = pos - lo
            v_lo, id_lo = paired_sorted[lo]
            v_hi, id_hi = paired_sorted[hi]
            v_max, id_max = paired_sorted[-1]
            manual_p95 = float(v_lo + frac * (v_hi - v_lo))
            abs_diff = abs(manual_p95 - new_t_p95)
            if abs_diff >= 1e-12:
                raise AssertionError(f"Manual quantile check failed: {manual_p95} vs {new_t_p95}")
            manual_check = {
                "category": cat,
                "n": n,
                "formula": "linear interpolation (numpy default): pos = 0.95 * (n - 1)",
                "pos": pos,
                "lo_index_0based": lo,
                "hi_index_0based": hi,
                "frac": frac,
                "lo_image": id_lo,
                "lo_score": v_lo,
                "hi_image": id_hi,
                "hi_score": v_hi,
                "max_image": id_max,
                "max_score": v_max,
                "manual_t_p95": manual_p95,
                "numpy_t_p95": new_t_p95,
                "abs_diff": abs_diff,
                "top5_scores": [{"rank_0based": n - 5 + i, "image": img, "score": val} for i, (val, img) in enumerate(paired_sorted[-5:])],
            }

        old_c = ref_before["categories"][cat]["center224"]
        old_m0_sha = ref_before["categories"][cat]["bank_sha256"]

        ref_after["categories"][cat]["bank_sha256"] = predictor.bank_sha256
        ref_after["categories"][cat]["center224"] = {
            "bank_type": M0PRIME_BANK_TYPE,
            "bank_sha256": predictor.bank_sha256,
            "calibration_source": "train_good_holdout20_seed42",
            "calibration_normal_count": len(scores),
            "t_p95": new_t_p95,
            "t_max": new_t_max,
        }

        calib_summary[cat] = {
            "calibration_normal_count": len(scores),
            "old_m0_dev_normal_count": int(ref_before["categories"][cat]["dev_normal_count"]),
            "score_min": float(np.min(scores)),
            "score_median": float(np.median(scores)),
            "score_mean": float(np.mean(scores)),
            "score_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "old_m0_t_p95": float(old_c["t_p95"]),
            "old_m0_t_max": float(old_c["t_max"]),
            "new_m0prime_t_p95": new_t_p95,
            "new_m0prime_t_max": new_t_max,
            "delta_t_p95_vs_m0": float(new_t_p95 - float(old_c["t_p95"])),
            "delta_t_max_vs_m0": float(new_t_max - float(old_c["t_max"])),
            "bc4_prime_t_p95": float(ref_before["categories"][cat]["four_window_agg2"]["t_p95"]),
            "bc4_prime_t_max": float(ref_before["categories"][cat]["four_window_agg2"]["t_max"]),
            "new_bank_sha256": predictor.bank_sha256,
            "old_m0_bank_sha256": old_m0_sha,
            "timing": {
                "load_seconds": float(predictor.load_seconds),
                "wall_seconds": float(wall_s),
                "model_seconds": float(model_s),
                "mean_ms_per_image": float(1000.0 * wall_s / len(scores)),
            },
        }

        print(
            f"[{now_iso()}] [CALIB-M0'][{cat:10s}] n={len(scores):2d} (old dev n={ref_before['categories'][cat]['dev_normal_count']:2d}) | "
            f"t_p95: {old_c['t_p95']:.4f} -> {new_t_p95:.4f} ({new_t_p95 - old_c['t_p95']:+.4f}) | "
            f"t_max: {old_c['t_max']:.4f} -> {new_t_max:.4f} ({new_t_max - old_c['t_max']:+.4f})",
            flush=True,
        )

        del predictor
        gc.collect()

    # Strictly verify four_window_agg2, recommended_protocol, dev_normal_count UNTOUCHED
    for cat in CATEGORIES:
        if ref_after["categories"][cat]["four_window_agg2"] != ref_before["categories"][cat]["four_window_agg2"]:
            raise RuntimeError(f"CRITICAL: four_window_agg2 mutated for {cat}!")
        if ref_after["categories"][cat]["recommended_protocol"] != ref_before["categories"][cat]["recommended_protocol"]:
            raise RuntimeError(f"CRITICAL: recommended_protocol mutated for {cat}!")
        if ref_after["categories"][cat]["dev_normal_count"] != ref_before["categories"][cat]["dev_normal_count"]:
            raise RuntimeError(f"CRITICAL: dev_normal_count mutated for {cat}!")

    write_json_atomic(REF_THRESHOLDS_PATH, ref_after)
    ref_after_sha = sha256_file(REF_THRESHOLDS_PATH)

    with CALIB_CSV_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "category", "label", "split_role", "center224_score"],
        )
        writer.writeheader()
        writer.writerows(calib_csv_rows)

    m0_after = snapshot_tree_shas(M0_DIRS)
    bc4_after = snapshot_tree_shas((BC4_LIVE_DIR,))
    if m0_after != m0_before:
        raise RuntimeError("CRITICAL: M0 artifacts changed during calibration!")
    if bc4_after != bc4_before:
        raise RuntimeError("CRITICAL: Bc(4)' artifacts changed during calibration!")

    elapsed_s = float(time.perf_counter() - t0_all)
    finished_iso = now_iso()
    summary = {
        "schema": "exp10-e1-m0prime-calibration-summary-v1",
        "started_at": started_iso,
        "finished_at": finished_iso,
        "elapsed_seconds": elapsed_s,
        "backend": backend,
        "bank_id": "M0'",
        "bank_type": M0PRIME_BANK_TYPE,
        "split_lists_path": SPLIT_LISTS_PATH.relative_to(REPO_ROOT).as_posix(),
        "split_lists_sha256": sha256_file(SPLIT_LISTS_PATH),
        "total_calibration_images": len(calib_csv_rows),
        "reference_thresholds_before_sha256": ref_before_sha,
        "reference_thresholds_after_sha256": ref_after_sha,
        "four_window_agg2_unchanged": True,
        "m0_assets_unchanged": True,
        "bc4_assets_unchanged": True,
        "manual_quantile_spot_check": manual_check,
        "categories": calib_summary,
    }
    write_json_atomic(CALIB_SUMMARY_PATH, summary)
    print(
        f"\n[{finished_iso}] === M0' CALIBRATION COMPLETE in {elapsed_s:.1f}s | "
        f"ref_thresholds sha256={ref_after_sha} | four_window_agg2_unchanged=True ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
