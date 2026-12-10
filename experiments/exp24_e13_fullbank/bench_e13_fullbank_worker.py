#!/usr/bin/env python3
"""Isolated subprocess worker for E13 full-bank AnomalyDINO CPU timing & peak memory."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import faiss
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "datasets-mvtec"
E7_DIR = REPO_ROOT / "experiments" / "exp12_e7_perf"
DINO_BANKS_DIR = OUT_DIR / "anomalydino_banks"

if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))
if str(E7_DIR) not in sys.path:
    sys.path.insert(0, str(E7_DIR))
sys.path.append(
    str(
        REPO_ROOT
        / "experiments/archive/exeriment0/takeover_20261107_2230/cpu_env/lib/python3.12/site-packages"
    )
)

import cv2  # noqa: E402
import power_guard  # noqa: E402
from adrepro.anomalydino_offline import load_bank, prepare_image  # noqa: E402
from adrepro.anomalydino_runner import load_local_dinov2  # noqa: E402
from adrepro.domains import d1_image  # noqa: E402

CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")
TARGET_CATEGORIES = ("screw", "metal_nut")
DINOV2_REPO = REPO_ROOT / "experiments/archive/exeriment1/repro/third_party/dinov2"
DINOV2_WEIGHTS = REPO_ROOT / "experiments/archive/exeriment1/repro/weights/dinov2_vits14_pretrain.pth"
DINOV2_WEIGHTS_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"

CSV_FIELDS = [
    "method",
    "runtime",
    "bank_category",
    "bank_or_config",
    "round",
    "category",
    "image_idx",
    "image",
    "label",
    "width",
    "height",
    "io_decode_ms",
    "resize_norm_ms",
    "backbone_ms",
    "scoring_ms",
    "aggregation_ms",
    "decision_ms",
    "predict_stage_ms",
    "fn_e2e_ms",
    "score",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_mem_self() -> dict[str, float]:
    status = Path("/proc/self/status").read_text(encoding="utf-8")
    vmrss_kib = 0.0
    vmhwm_kib = 0.0
    for line in status.splitlines():
        if line.startswith("VmRSS:"):
            vmrss_kib = float(line.split()[1])
        elif line.startswith("VmHWM:"):
            vmhwm_kib = float(line.split()[1])
    ru_maxrss_kib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "vmrss_mib": vmrss_kib / 1024.0,
        "vmhwm_mib": vmhwm_kib / 1024.0,
        "ru_maxrss_mib": ru_maxrss_kib / 1024.0,
    }


def run_anomalydino_image(
    model,
    index: faiss.IndexFlatL2,
    bank_category: str,
    bank_sha256: str,
    img_path: Path,
    rel_image: str,
    protocol_label: str,
) -> tuple[dict, np.ndarray]:
    t_e2e_0 = time.perf_counter()
    with Image.open(img_path) as im:
        im.load()
        src = im.convert("RGB")
    img_w, img_h = src.size
    t_dec1 = time.perf_counter()

    crop = d1_image(src)
    tensor, geo = prepare_image(crop, "d1", shorter_edge=448, patch_size=14)
    t_res1 = time.perf_counter()

    with torch.inference_mode():
        result = model.get_intermediate_layers(tensor)[0]
    features = result.detach().cpu().numpy()
    if features.ndim != 3 or features.shape[0] != 1:
        raise ValueError("expected batched patch tokens")
    features = np.ascontiguousarray(features[0], dtype=np.float32)
    if features.shape[0] != math.prod(geo["grid_hw"]) or not np.isfinite(features).all():
        raise ValueError("invalid patch tokens")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("zero patch token")
    tokens = np.ascontiguousarray(features / norms, dtype=np.float32)
    t_b1 = time.perf_counter()

    faiss.normalize_L2(tokens)
    dist, neighbors = index.search(tokens, 1)
    distances = dist[:, 0] / 2.0
    if (neighbors < 0).any() or not np.isfinite(distances).all():
        raise ValueError("invalid FAISS result")
    count = max(1, int(len(distances) * 0.01))
    image_score = float(np.sort(distances)[-count:].mean())
    grid = distances.reshape(geo["grid_hw"])
    amap = cv2.resize(grid, tuple(geo["original_wh"]), interpolation=cv2.INTER_LINEAR)
    amap = gaussian_filter(amap, sigma=4).astype(np.float32)
    if not math.isfinite(image_score) or not np.isfinite(amap).all():
        raise ValueError("invalid AnomalyDINO map")
    t_c1 = time.perf_counter()

    t_e0 = time.perf_counter()
    _payload = {
        "category": bank_category,
        "protocol": protocol_label,
        "image": rel_image,
        "score": image_score,
        "threshold": None,
        "result": "uncalibrated",
        "backend": "pytorch",
        "bank_sha256": bank_sha256,
    }
    t_e1 = time.perf_counter()

    io_decode_ms = (t_dec1 - t_e2e_0) * 1000.0
    resize_norm_ms = (t_res1 - t_dec1) * 1000.0
    backbone_ms = (t_b1 - t_res1) * 1000.0
    scoring_ms = (t_c1 - t_b1) * 1000.0
    aggregation_ms = 0.0
    decision_ms = (t_e1 - t_e0) * 1000.0
    predict_stage_ms = resize_norm_ms + backbone_ms + scoring_ms + aggregation_ms
    fn_e2e_ms = (t_e1 - t_e2e_0) * 1000.0

    rec = {
        "width": img_w,
        "height": img_h,
        "io_decode_ms": io_decode_ms,
        "resize_norm_ms": resize_norm_ms,
        "backbone_ms": backbone_ms,
        "scoring_ms": scoring_ms,
        "aggregation_ms": aggregation_ms,
        "decision_ms": decision_ms,
        "predict_stage_ms": predict_stage_ms,
        "fn_e2e_ms": fn_e2e_ms,
        "score": image_score,
    }
    return rec, amap


def build_dev_image_list() -> list[dict]:
    split_data = json.loads((REPO_ROOT / "splits" / "dev_182.json").read_text(encoding="utf-8"))
    by_cat: dict[str, list[dict]] = {c: [] for c in CATEGORIES}
    for r in split_data["rows"]:
        by_cat[r["category"]].append(r)
    ordered: list[dict] = []
    for c in CATEGORIES:
        by_cat[c].sort(key=lambda x: x["image"])
        ordered.extend(by_cat[c])
    assert len(ordered) == 182
    return ordered


def run_timing(args) -> int:
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)

    bank_cat = args.category
    dev_rows = build_dev_image_list()
    cat_only_rows = [r for r in dev_rows if r["category"] == bank_cat]

    cat_dir = DINO_BANKS_DIR / bank_cat
    identity = json.loads((cat_dir / "identity.json").read_text(encoding="utf-8"))
    n_build_imgs = len(identity["references"])
    bank_config_label = f"dinov2_vits14_full80pct_{n_build_imgs}imgs_rot8_{bank_cat}"
    protocol_label = f"center224_d1_448_full80pct_{n_build_imgs}imgs_rot8"

    started_iso = now_iso()
    loadavg_start = list(os.getloadavg())
    power_start = power_guard.require_ac_online(f"e13fb:anomalydino:{bank_cat}:start")
    t_wall0 = time.perf_counter()

    mem_timeline = [{"stage": "process_start", **read_mem_self()}]

    model = load_local_dinov2(
        DINOV2_REPO,
        DINOV2_WEIGHTS,
        DINOV2_WEIGHTS_SHA,
        device="cpu",
        model_name="dinov2_vits14",
    )
    mem_timeline.append({"stage": "model_loaded", **read_mem_self()})

    t_init0 = time.perf_counter()
    bank, bmeta = load_bank(cat_dir / "bank", identity)
    faiss.normalize_L2(bank)
    index = faiss.IndexFlatL2(bank.shape[1])
    index.add(bank)
    init_load_index_s = time.perf_counter() - t_init0
    mem_timeline.append({"stage": f"{bank_cat}:after_init", **read_mem_self()})

    # Warmup (default 2 images from target category, same as E13)
    warmup_recs = []
    for wi in range(args.warmup):
        wr = cat_only_rows[wi % len(cat_only_rows)]
        rec, _ = run_anomalydino_image(
            model,
            index,
            bank_cat,
            bmeta["bank_file_sha256"],
            DATA_ROOT / wr["category"] / wr["image"],
            wr["image"],
            protocol_label,
        )
        warmup_recs.append(rec)
    mem_timeline.append({"stage": f"{bank_cat}:after_warmup", **read_mem_self()})

    if warmup_recs:
        avg_warm_s = sum(r["predict_stage_ms"] for r in warmup_recs) / len(warmup_recs) / 1000.0
        est_total_min = avg_warm_s * len(dev_rows) * args.repeats / 60.0
        print(
            f"[{now_iso()}] {bank_cat} init={init_load_index_s:.2f}s, "
            f"warmup({args.warmup}) avg predict_stage={avg_warm_s*1000.0:.2f}ms, "
            f"est {len(dev_rows)}x{args.repeats}={len(dev_rows)*args.repeats} imgs ≈ {est_total_min:.1f} min",
            flush=True,
        )

    raw_csv = OUT_DIR / f"raw_anomalydino_{bank_cat}_pytorch.csv"
    meta_path = OUT_DIR / f"meta_anomalydino_{bank_cat}_pytorch.json"

    all_rows: list[dict] = []
    round_records: list[dict] = []

    with raw_csv.open("w", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=CSV_FIELDS)
        writer.writeheader()
        f_csv.flush()

        for rep in range(1, args.repeats + 1):
            r_started_iso = now_iso()
            r_loadavg_start = list(os.getloadavg())
            r_power_start = power_guard.require_ac_online(f"e13fb:{bank_cat}:r{rep}:start")
            r_t0 = time.perf_counter()

            for idx, row in enumerate(dev_rows):
                if idx > 0 and idx % 20 == 0:
                    power_guard.require_ac_online(f"e13fb:{bank_cat}:r{rep}:idx{idx}", fast=True)
                img_cat = row["category"]
                rec, _ = run_anomalydino_image(
                    model,
                    index,
                    bank_cat,
                    bmeta["bank_file_sha256"],
                    DATA_ROOT / img_cat / row["image"],
                    row["image"],
                    protocol_label,
                )
                csv_row = {
                    "method": "AnomalyDINO",
                    "runtime": "pytorch",
                    "bank_category": bank_cat,
                    "bank_or_config": bank_config_label,
                    "round": rep,
                    "category": img_cat,
                    "image_idx": idx,
                    "image": row["image"],
                    "label": int(row["label"]),
                    "width": rec["width"],
                    "height": rec["height"],
                    "io_decode_ms": f"{rec['io_decode_ms']:.6f}",
                    "resize_norm_ms": f"{rec['resize_norm_ms']:.6f}",
                    "backbone_ms": f"{rec['backbone_ms']:.6f}",
                    "scoring_ms": f"{rec['scoring_ms']:.6f}",
                    "aggregation_ms": f"{rec['aggregation_ms']:.6f}",
                    "decision_ms": f"{rec['decision_ms']:.6f}",
                    "predict_stage_ms": f"{rec['predict_stage_ms']:.6f}",
                    "fn_e2e_ms": f"{rec['fn_e2e_ms']:.6f}",
                    "score": f"{rec['score']:.10f}",
                }
                all_rows.append(csv_row)
                writer.writerow(csv_row)
                if idx % 20 == 19:
                    f_csv.flush()

            f_csv.flush()
            r_wall = time.perf_counter() - r_t0
            r_finished_iso = now_iso()
            r_loadavg_end = list(os.getloadavg())
            r_power_end = power_guard.require_ac_online(f"e13fb:{bank_cat}:r{rep}:end")
            mem_timeline.append({"stage": f"{bank_cat}:after_round_{rep}", **read_mem_self()})

            round_records.append(
                {
                    "round": rep,
                    "images_completed": len(dev_rows),
                    "started_at": r_started_iso,
                    "finished_at": r_finished_iso,
                    "wall_seconds": round(r_wall, 3),
                    "loadavg_start": r_loadavg_start,
                    "loadavg_end": r_loadavg_end,
                    "power_start": r_power_start,
                    "power_end": r_power_end,
                }
            )
            print(
                f"[{r_finished_iso}] {bank_cat} round {rep}/{args.repeats} finished: "
                f"{len(dev_rows)} imgs in {r_wall:.1f}s, VmHWM={mem_timeline[-1]['vmhwm_mib']:.2f} MiB",
                flush=True,
            )

            # Checkpoint meta after every completed round
            partial_meta = {
                "schema": "exp24-e13-fullbank-timing-meta-v1",
                "method": "AnomalyDINO",
                "runtime": "pytorch",
                "bank_category": bank_cat,
                "bank_or_config": bank_config_label,
                "bank_shape": list(bank.shape),
                "bank_sha256": bmeta["bank_file_sha256"],
                "dataset": "dev_182",
                "total_images_per_round": len(dev_rows),
                "repeats_target": args.repeats,
                "repeats_completed": rep,
                "warmup_per_cat": args.warmup,
                "total_rows": len(all_rows),
                "started_at": started_iso,
                "finished_at": r_finished_iso,
                "wall_seconds": round(time.perf_counter() - t_wall0, 3),
                "init_load_and_index_seconds": round(init_load_index_s, 3),
                "loadavg_start": loadavg_start,
                "loadavg_end": r_loadavg_end,
                "power_start": power_start,
                "power_end": r_power_end,
                "threads": {
                    "torch_num_threads": int(torch.get_num_threads()),
                    "faiss_omp_max_threads": int(faiss.omp_get_max_threads()),
                    "ort_intra_op_num_threads": None,
                    "ort_inter_op_num_threads": None,
                },
                "rounds": round_records,
                "peak_memory_process": read_mem_self(),
                "memory_timeline": mem_timeline,
                "raw_csv": raw_csv.relative_to(REPO_ROOT).as_posix(),
            }
            meta_path.write_text(json.dumps(partial_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    wall_seconds = time.perf_counter() - t_wall0
    finished_iso = now_iso()
    loadavg_end = list(os.getloadavg())
    power_end = power_guard.require_ac_online(f"e13fb:anomalydino:{bank_cat}:end")
    mem_final = read_mem_self()

    final_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    final_meta["finished_at"] = finished_iso
    final_meta["wall_seconds"] = round(wall_seconds, 3)
    final_meta["loadavg_end"] = loadavg_end
    final_meta["power_end"] = power_end
    final_meta["peak_memory_process"] = mem_final
    meta_path.write_text(json.dumps(final_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[{finished_iso}] DONE {bank_cat}/pytorch: {len(all_rows)} rows in {wall_seconds:.1f}s, "
        f"VmHWM={mem_final['vmhwm_mib']:.2f} MiB, ru_maxrss={mem_final['ru_maxrss_mib']:.2f} MiB",
        flush=True,
    )
    return 0


def run_mem_probe(args) -> int:
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)

    bank_cat = args.category
    split_data = json.loads((REPO_ROOT / "splits" / "dev_182.json").read_text(encoding="utf-8"))
    cat_rows = sorted(
        [r for r in split_data["rows"] if r["category"] == bank_cat],
        key=lambda x: x["image"],
    )
    img_path = DATA_ROOT / bank_cat / cat_rows[0]["image"]

    mem_before = read_mem_self()
    t0 = time.perf_counter()

    model = load_local_dinov2(
        DINOV2_REPO,
        DINOV2_WEIGHTS,
        DINOV2_WEIGHTS_SHA,
        device="cpu",
        model_name="dinov2_vits14",
    )
    cat_dir = DINO_BANKS_DIR / bank_cat
    identity = json.loads((cat_dir / "identity.json").read_text(encoding="utf-8"))
    n_build_imgs = len(identity["references"])
    protocol_label = f"center224_d1_448_full80pct_{n_build_imgs}imgs_rot8"

    bank, bmeta = load_bank(cat_dir / "bank", identity)
    faiss.normalize_L2(bank)
    index = faiss.IndexFlatL2(bank.shape[1])
    index.add(bank)
    t_init = (time.perf_counter() - t0) * 1000.0
    mem_after_init = read_mem_self()

    for wi in range(args.warmup):
        wr = cat_rows[wi % len(cat_rows)]
        run_anomalydino_image(
            model,
            index,
            bank_cat,
            bmeta["bank_file_sha256"],
            DATA_ROOT / bank_cat / wr["image"],
            wr["image"],
            protocol_label,
        )
    run_anomalydino_image(
        model,
        index,
        bank_cat,
        bmeta["bank_file_sha256"],
        img_path,
        cat_rows[0]["image"],
        protocol_label,
    )
    mem_after_infer = read_mem_self()

    payload = {
        "method": "AnomalyDINO",
        "runtime": "pytorch",
        "category": bank_cat,
        "trial": args.trial,
        "bank_shape": list(bank.shape),
        "warmup": args.warmup,
        "cold_init_ms": round(t_init, 3),
        "mem_before": mem_before,
        "mem_after_init": mem_after_init,
        "mem_after_infer": mem_after_infer,
    }
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("timing", "mem_probe"), required=True)
    ap.add_argument("--category", choices=TARGET_CATEGORIES, required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--trial", type=int, default=1)
    args = ap.parse_args()

    if args.mode == "timing":
        return run_timing(args)
    return run_mem_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
