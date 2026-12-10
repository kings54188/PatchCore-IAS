#!/usr/bin/env python3
"""E7 (P-D) Segmented Latency Benchmark on Delivered Banks (M0' & Bc(4)').

Reuses app/src/adrepro/system_inference.py (FullShotPredictor, ONNX CPU FP32)
without modifying app/ code. Measures 5 non-overlapping segments + end-to-end
single-image latency using time.perf_counter() (ms) across 3 continuous repeats
in the same process (no cache clearing between repeats).

Segments:
  (a) preprocess_ms  : image disk read + RGB decode + resize/crop + tensor normalization
                       (broken down into io_decode_ms + resize_norm_ms)
  (b) backbone_ms    : ONNX backbone forward (layer2/layer3) + patchify/align/preprocess/aggregate
                       (broken down into ort_forward_ms + patch_embed_ms)
  (c) scoring_ms     : FAISS coreset nearest-neighbor search + upsample + RescaleSegmentor + checks
                       (broken down into faiss_nn_ms + seg_smooth_ms)
  (d) aggregation_ms : four-window overlap fusion + Agg-2 (K=256) (0.0 in center224 mode)
  (e) decision_ms    : threshold comparison (t_p95) + result dict assembly
  fn_e2e_ms          : single outer perf_counter span from disk open to decision return
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import faiss
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "datasets-mvtec"

if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import power_guard  # noqa: E402
from adrepro import system_inference as si  # noqa: E402
from adrepro.domains import d1_image  # noqa: E402
from adrepro.patchcore_d1 import PREPROCESS, d1_tensor  # noqa: E402

CATEGORIES = si.CATEGORIES
PROTOCOLS = (si.PROTOCOL_CENTER, si.PROTOCOL_FOUR_WINDOW)

CSV_FIELDS = [
    "dataset",
    "protocol",
    "bank_id",
    "category",
    "repeat",
    "image_idx",
    "image",
    "label",
    "width",
    "height",
    "preprocess_ms",
    "io_decode_ms",
    "resize_norm_ms",
    "backbone_ms",
    "ort_forward_ms",
    "patch_embed_ms",
    "scoring_ms",
    "faiss_nn_ms",
    "seg_smooth_ms",
    "aggregation_ms",
    "decision_ms",
    "fn_e2e_ms",
    "predict_stage_ms",
    "model_core_ms",
    "segment_sum_ms",
    "residual_ms",
    "score",
    "threshold",
    "result",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def get_system_info(
    ort_intra_active: int | None = None,
    ort_inter_active: int | None = None,
) -> dict:
    topo = power_guard.read_cpu_topology()
    freq = power_guard.read_cpu_freq_policy()
    power = power_guard.read_ac_and_battery()

    mem_total_kib = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kib = int(line.split()[1])
                break
    except Exception:
        pass

    return {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": topo["cpu_model"],
        "physical_cores": topo["physical_cores"],
        "logical_cores": topo["logical_cores"],
        "cpu_min_mhz": topo["cpu_min_mhz"],
        "cpu_max_mhz": topo["cpu_max_mhz"],
        "scaling_governor": freq["scaling_governor"],
        "energy_performance_preference": freq["energy_performance_preference"],
        "ac_online": power["ac_online"],
        "battery_capacity_pct": power["battery_capacity_pct"],
        "battery_status": power["battery_status"],
        "mem_total_kib": mem_total_kib,
        "mem_total_gib": round(mem_total_kib / (1024.0 * 1024.0), 3) if mem_total_kib else None,
        "torch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "faiss_version": faiss.__version__,
        "ort_intra_op_num_threads": ort_intra_active,
        "ort_inter_op_num_threads": ort_inter_active,
        "torch_num_threads_active": int(torch.get_num_threads()),
        "faiss_nn_workers_configured": 1,
        "faiss_omp_active_threads": int(faiss.omp_get_max_threads()),
        "execution_mode": "single_process_serial",
    }


def _run_tile_segmented(predictor: si.FullShotPredictor, crop_224: Image.Image) -> tuple[dict, dict]:
    """Execute exact _predict_tile_onnx steps with fine-grained non-overlapping timers."""
    t_norm0 = time.perf_counter()
    inp_np = d1_tensor(crop_224, PREPROCESS).numpy()
    t_norm1 = time.perf_counter()

    # (b) Backbone feature extraction: ORT forward + PatchMaker/align/Preprocessing/Aggregator
    t_b0 = time.perf_counter()
    l2_np, l3_np = predictor._ort_session.run(["layer2", "layer3"], {"input": inp_np})
    t_ort1 = time.perf_counter()

    feats = [torch.from_numpy(l2_np), torch.from_numpy(l3_np)]
    with torch.no_grad():
        patched = [predictor._patch_maker.patchify(x, return_spatial_info=True) for x in feats]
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
        features = predictor._preprocessing(features)
        features = predictor._aggregator(features)
        feat_np = features.detach().cpu().numpy()
    t_b1 = time.perf_counter()

    # (c) Library retrieval / scoring: FAISS nearest neighbor + upsample + RescaleSegmentor + checks
    t_c0 = time.perf_counter()
    with torch.no_grad():
        scores, distances, indices = predictor._scorer.predict([feat_np])
        t_faiss1 = time.perf_counter()
        h, w = patch_shapes[0]
        distances, indices = np.asarray(distances), np.asarray(indices)
        scores = np.asarray(scores)
        k = predictor._scorer.n_nearest_neighbours
        if distances.shape != (h * w, k) or indices.shape != (h * w, k) or scores.size != h * w:
            raise ValueError("patch grid / distance dimensions disagree")
        grid = scores.reshape(h, w)
        unsmoothed = F.interpolate(
            torch.as_tensor(grid)[None, None].float(),
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
        smoothed = np.asarray(predictor._segmentor.convert_to_segmentation(grid[None])[0], dtype=np.float32)
        values = [distances, grid, unsmoothed, smoothed]
        if (
            (indices < 0).any()
            or any(not np.isfinite(a).all() for a in values)
            or not np.allclose(grid.ravel(), distances.mean(axis=1))
        ):
            raise ValueError("nonfinite or inconsistent distances")
        tile_score = float(grid.max())
    t_c1 = time.perf_counter()

    timings = {
        "norm_ms": (t_norm1 - t_norm0) * 1000.0,
        "ort_forward_ms": (t_ort1 - t_b0) * 1000.0,
        "patch_embed_ms": (t_b1 - t_ort1) * 1000.0,
        "backbone_ms": (t_b1 - t_b0) * 1000.0,
        "faiss_nn_ms": (t_faiss1 - t_c0) * 1000.0,
        "seg_smooth_ms": (t_c1 - t_faiss1) * 1000.0,
        "scoring_ms": (t_c1 - t_c0) * 1000.0,
    }
    outputs = {
        "image_score": tile_score,
        "smoothed": smoothed,
    }
    return outputs, timings


def run_image_segmented(
    predictor: si.FullShotPredictor,
    img_path: Path,
    rel_image: str,
    threshold_val: float,
) -> tuple[dict, np.ndarray]:
    """Run one image end-to-end with 5-segment timing."""
    protocol = predictor.protocol
    category = predictor.category

    t_e2e_start = time.perf_counter()

    if protocol == si.PROTOCOL_CENTER:
        t_a0 = time.perf_counter()
        with Image.open(img_path) as im:
            im.load()
            src = im.convert("RGB")
        img_w, img_h = src.size
        t_dec1 = time.perf_counter()
        crop = d1_image(src)
        t_res1 = time.perf_counter()

        tile_out, t_tile = _run_tile_segmented(predictor, crop)

        io_decode_ms = (t_dec1 - t_a0) * 1000.0
        resize_norm_ms = (t_res1 - t_dec1) * 1000.0 + t_tile["norm_ms"]
        preprocess_ms = io_decode_ms + resize_norm_ms
        backbone_ms = t_tile["backbone_ms"]
        ort_forward_ms = t_tile["ort_forward_ms"]
        patch_embed_ms = t_tile["patch_embed_ms"]
        scoring_ms = t_tile["scoring_ms"]
        faiss_nn_ms = t_tile["faiss_nn_ms"]
        seg_smooth_ms = t_tile["seg_smooth_ms"]
        aggregation_ms = 0.0
        image_score = float(tile_out["image_score"])
        final_map = tile_out["smoothed"]
    else:
        t_a0 = time.perf_counter()
        with Image.open(img_path) as im:
            im.load()
            src = im.convert("RGB")
        img_w, img_h = src.size
        t_dec1 = time.perf_counter()
        canvas = src.resize((256, 256), Image.Resampling.BILINEAR)
        tiles = [canvas.crop((x, y, x + 224, y + 224)) for x, y in si.TILES_C]
        t_crop1 = time.perf_counter()

        io_decode_ms = (t_dec1 - t_a0) * 1000.0
        resize_norm_ms = (t_crop1 - t_dec1) * 1000.0
        backbone_ms = 0.0
        ort_forward_ms = 0.0
        patch_embed_ms = 0.0
        scoring_ms = 0.0
        faiss_nn_ms = 0.0
        seg_smooth_ms = 0.0

        tile_scores: list[float] = []
        smoothed_tiles: list[np.ndarray] = []
        for tile in tiles:
            tile_out, t_tile = _run_tile_segmented(predictor, tile)
            resize_norm_ms += t_tile["norm_ms"]
            backbone_ms += t_tile["backbone_ms"]
            ort_forward_ms += t_tile["ort_forward_ms"]
            patch_embed_ms += t_tile["patch_embed_ms"]
            scoring_ms += t_tile["scoring_ms"]
            faiss_nn_ms += t_tile["faiss_nn_ms"]
            seg_smooth_ms += t_tile["seg_smooth_ms"]
            tile_scores.append(float(tile_out["image_score"]))
            smoothed_tiles.append(np.asarray(tile_out["smoothed"], dtype=np.float32))

        preprocess_ms = io_decode_ms + resize_norm_ms

        # (d) Four-window aggregation (overlap-weighted fusion + Agg-2 top-256 mean)
        t_d0 = time.perf_counter()
        fused_256 = si.fuse_four_window_maps(smoothed_tiles)
        agg2_score = si.topk_mean(fused_256, si.AGG2_TOP_K)
        _agg0 = float(max(tile_scores))
        _agg1 = float(fused_256.max())
        t_d1 = time.perf_counter()
        aggregation_ms = (t_d1 - t_d0) * 1000.0
        image_score = float(agg2_score)
        final_map = fused_256

    # (e) Threshold decision & result payload assembly
    t_e0 = time.perf_counter()
    if not math.isfinite(image_score):
        raise ValueError("invalid image score")
    result_label = "normal" if image_score < threshold_val else "review"
    _payload = {
        "category": category,
        "protocol": protocol,
        "image": rel_image,
        "score": image_score,
        "threshold": threshold_val,
        "threshold_source": "dev_p95",
        "result": result_label,
        "backend": predictor.backend,
        "bank_sha256": predictor.bank_sha256,
    }
    t_e1 = time.perf_counter()
    decision_ms = (t_e1 - t_e0) * 1000.0
    fn_e2e_ms = (t_e1 - t_e2e_start) * 1000.0

    segment_sum_ms = preprocess_ms + backbone_ms + scoring_ms + aggregation_ms + decision_ms
    predict_stage_ms = resize_norm_ms + backbone_ms + scoring_ms + aggregation_ms
    model_core_ms = backbone_ms + scoring_ms + aggregation_ms

    rec = {
        "width": img_w,
        "height": img_h,
        "preprocess_ms": preprocess_ms,
        "io_decode_ms": io_decode_ms,
        "resize_norm_ms": resize_norm_ms,
        "backbone_ms": backbone_ms,
        "ort_forward_ms": ort_forward_ms,
        "patch_embed_ms": patch_embed_ms,
        "scoring_ms": scoring_ms,
        "faiss_nn_ms": faiss_nn_ms,
        "seg_smooth_ms": seg_smooth_ms,
        "aggregation_ms": aggregation_ms,
        "decision_ms": decision_ms,
        "fn_e2e_ms": fn_e2e_ms,
        "predict_stage_ms": predict_stage_ms,
        "model_core_ms": model_core_ms,
        "segment_sum_ms": segment_sum_ms,
        "residual_ms": fn_e2e_ms - segment_sum_ms,
        "score": image_score,
        "threshold": threshold_val,
        "result": result_label,
    }
    return rec, final_map


def verify_parity(predictor: si.FullShotPredictor, img_path: Path, rel_image: str, threshold_val: float) -> dict:
    """Assert exact numerical parity between unmodified FullShotPredictor and segmented runner."""
    with Image.open(img_path) as im:
        im.load()
        src = im.convert("RGB")
    if predictor.protocol == si.PROTOCOL_CENTER:
        _, ref_stages = predictor.predict(src)
    else:
        _, ref_stages = predictor.predict_four_window(src)

    seg_rec, seg_map = run_image_segmented(predictor, img_path, rel_image, threshold_val)
    score_diff = abs(float(seg_rec["score"]) - float(ref_stages["image_score"]))
    map_diff = float(np.max(np.abs(np.asarray(seg_map, dtype=np.float64) - np.asarray(ref_stages["smoothed"], dtype=np.float64))))
    if score_diff > 1e-12 or map_diff > 1e-7:
        raise RuntimeError(
            f"Parity mismatch for {predictor.category}/{predictor.protocol}: "
            f"score_diff={score_diff}, map_diff={map_diff}"
        )
    return {
        "image": rel_image,
        "ref_score": float(ref_stages["image_score"]),
        "seg_score": float(seg_rec["score"]),
        "score_abs_diff": score_diff,
        "map_max_abs_diff": map_diff,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("holdout421", "dev182"), required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--limit-per-cat", type=int, default=0, help="Debug only: limit images per category (0=all)")
    args = ap.parse_args()

    split_path = REPO_ROOT / "splits" / ("holdout_421.json" if args.dataset == "holdout421" else "dev_182.json")
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    rows_all = split_data["rows"]

    banks_cfg = json.loads((REPO_ROOT / "results/final/banks_config.json").read_text(encoding="utf-8"))
    ref_thresholds = json.loads((REPO_ROOT / "app/system/reference_thresholds.json").read_text(encoding="utf-8"))

    by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for r in rows_all:
        by_cat[r["category"]].append(r)
    for c in CATEGORIES:
        by_cat[c].sort(key=lambda x: x["image"])
        if args.limit_per_cat > 0:
            by_cat[c] = by_cat[c][: args.limit_per_cat]

    out_csv = OUT_DIR / f"{args.dataset}_segmented_raw.csv"
    out_meta = OUT_DIR / f"{args.dataset}_segmented_meta.json"
    if args.limit_per_cat > 0:
        out_csv = OUT_DIR / f"_dryrun_{args.dataset}_segmented_raw.csv"
        out_meta = OUT_DIR / f"_dryrun_{args.dataset}_segmented_meta.json"

    started_iso = now_iso()
    loadavg_start = list(os.getloadavg())
    t_wall0 = time.perf_counter()

    power_start = power_guard.require_ac_online(f"{args.dataset}:start")
    repeat_telemetry: list[dict] = []
    ort_intra_active: int | None = None
    ort_inter_active: int | None = None
    post_init_threads_recorded: dict | None = None

    parity_checks: dict[str, dict[str, dict]] = {}
    bank_verified: dict[str, dict[str, str]] = {}
    all_records: list[dict] = []

    print(
        f"[{started_iso}] Starting E7 segmented benchmark: dataset={args.dataset} "
        f"(n_images={sum(len(v) for v in by_cat.values())}, repeats={args.repeats}, warmup={args.warmup}), "
        f"AC={power_start['ac_online']} (bat={power_start['battery_capacity_pct']}% {power_start['battery_status']}), "
        f"gov={power_start['scaling_governor']}/{power_start['energy_performance_preference']}, "
        f"loadavg={loadavg_start}",
        flush=True,
    )

    for protocol in PROTOCOLS:
        slot = "center" if protocol == si.PROTOCOL_CENTER else "four_window"
        bank_id = banks_cfg[slot]["bank_id"]
        parity_checks[protocol] = {}
        bank_verified[protocol] = {}

        for cat in CATEGORIES:
            cat_rows = by_cat[cat]
            expected_sha = banks_cfg[slot]["categories"][cat]["bank_npy_sha256"]
            th_val = float(ref_thresholds["categories"][cat][protocol]["t_p95"])

            predictor = si.FullShotPredictor(cat, backend="onnx", protocol=protocol)
            if predictor.backend != "onnx":
                raise RuntimeError(f"Expected onnx backend, got {predictor.backend}")
            if predictor.bank_sha256 != expected_sha:
                raise RuntimeError(f"Bank SHA mismatch for {cat}/{protocol}: {predictor.bank_sha256} != {expected_sha}")
            bank_verified[protocol][cat] = predictor.bank_sha256

            if post_init_threads_recorded is None:
                so = predictor._ort_session.get_session_options()
                ort_intra_active = int(so.intra_op_num_threads)
                ort_inter_active = int(so.inter_op_num_threads)
                post_init_threads_recorded = {
                    "recorded_after": f"{protocol}/{cat}",
                    "ort_intra_op_num_threads": ort_intra_active,
                    "ort_inter_op_num_threads": ort_inter_active,
                    "torch_num_threads_active": int(torch.get_num_threads()),
                    "faiss_omp_active_threads": int(faiss.omp_get_max_threads()),
                }

            first_path = DATA_ROOT / cat / cat_rows[0]["image"]
            for _ in range(args.warmup):
                run_image_segmented(predictor, first_path, cat_rows[0]["image"], th_val)

            parity = verify_parity(predictor, first_path, cat_rows[0]["image"], th_val)
            parity_checks[protocol][cat] = parity

            cat_t0 = time.perf_counter()
            cat_e2e_by_rep: list[list[float]] = []
            for rep in range(1, args.repeats + 1):
                rep_start_tel = power_guard.require_ac_online(f"{args.dataset}:{protocol}:{cat}:rep{rep}:start")
                rep_vals: list[float] = []
                for idx, row in enumerate(cat_rows):
                    img_path = DATA_ROOT / cat / row["image"]
                    rec, _ = run_image_segmented(predictor, img_path, row["image"], th_val)
                    power_guard.require_ac_online(f"{args.dataset}:{protocol}:{cat}:rep{rep}:img{idx}", fast=True)
                    rep_vals.append(rec["fn_e2e_ms"])
                    out_row = {
                        "dataset": args.dataset,
                        "protocol": protocol,
                        "bank_id": bank_id,
                        "category": cat,
                        "repeat": rep,
                        "image_idx": idx,
                        "image": row["image"],
                        "label": int(row["label"]),
                    }
                    out_row.update(rec)
                    all_records.append(out_row)
                rep_end_tel = power_guard.require_ac_online(f"{args.dataset}:{protocol}:{cat}:rep{rep}:end")
                repeat_telemetry.append(
                    {
                        "protocol": protocol,
                        "category": cat,
                        "repeat": rep,
                        "n_images": len(cat_rows),
                        "start": rep_start_tel,
                        "end": rep_end_tel,
                    }
                )
                cat_e2e_by_rep.append(rep_vals)

            cat_wall_s = time.perf_counter() - cat_t0
            rep_means = [round(float(np.mean(v)), 2) for v in cat_e2e_by_rep]
            rep_p95s = [round(float(np.percentile(v, 95)), 2) for v in cat_e2e_by_rep]
            print(
                f"[{now_iso()}] {args.dataset} | {protocol:16s} | {cat:10s} (n={len(cat_rows):3d} x {args.repeats}) "
                f"fn_e2e mean_by_rep={rep_means} ms, p95_by_rep={rep_p95s} ms, "
                f"parity_diff={parity['score_abs_diff']:.1e}, wall={cat_wall_s:.1f}s",
                flush=True,
            )

    power_end = power_guard.require_ac_online(f"{args.dataset}:end")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(all_records)

    finished_iso = now_iso()
    loadavg_end = list(os.getloadavg())
    wall_total_s = time.perf_counter() - t_wall0

    all_ac_ok = (
        power_start["ac_online"] == 1
        and power_end["ac_online"] == 1
        and all(rt["start"]["ac_online"] == 1 and rt["end"]["ac_online"] == 1 for rt in repeat_telemetry)
    )

    meta = {
        "schema": "exp12-e7-segmented-meta-v2-ac",
        "power_mode": "ac_online_verified" if all_ac_ok else "UNVERIFIED",
        "ac_online_all_verified": all_ac_ok,
        "dataset": args.dataset,
        "split_path": str(split_path.relative_to(REPO_ROOT)),
        "repeats": args.repeats,
        "warmup_per_cat": args.warmup,
        "limit_per_cat": args.limit_per_cat,
        "counts_per_category": {c: len(by_cat[c]) for c in CATEGORIES},
        "total_images": sum(len(v) for v in by_cat.values()),
        "total_rows": len(all_records),
        "started_at": started_iso,
        "finished_at": finished_iso,
        "wall_seconds": round(wall_total_s, 3),
        "loadavg_start": loadavg_start,
        "loadavg_end": loadavg_end,
        "system_info": get_system_info(ort_intra_active, ort_inter_active),
        "post_init_threads_recorded": post_init_threads_recorded,
        "power_telemetry_start": power_start,
        "power_telemetry_end": power_end,
        "repeat_telemetry": repeat_telemetry,
        "bank_sha256_verified": bank_verified,
        "parity_checks": parity_checks,
        "output_csv": str(out_csv.relative_to(REPO_ROOT)),
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{finished_iso}] DONE {args.dataset}: {len(all_records)} rows -> {out_csv.relative_to(REPO_ROOT)} "
        f"(wall={wall_total_s:.1f}s, loadavg_end={loadavg_end})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
