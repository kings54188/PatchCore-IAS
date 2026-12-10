#!/usr/bin/env python3
"""Resume E13 full-bank screw timing: round 3, image_idx 160-181 only.

Appends to the existing raw CSV (never overwrites) and updates the meta JSON
with a round-3 record plus an honest resume note (fresh process, model+bank
reloaded, warmup 2). Does NOT touch metal_nut.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import faiss
import torch

# The worker lives in this same directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_e13_fullbank_worker as W  # noqa: E402
import power_guard  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

BANK_CAT = "screw"
ROUND = 3
IDX_START, IDX_END = 160, 182  # [160, 182)


def main() -> int:
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)
    power_guard.require_ac_online("e13fb-resume:screw:start")

    dev_rows = W.build_dev_image_list()
    assert len(dev_rows) == 182
    cat_only_rows = [r for r in dev_rows if r["category"] == BANK_CAT]

    cat_dir = W.DINO_BANKS_DIR / BANK_CAT
    identity = json.loads((cat_dir / "identity.json").read_text(encoding="utf-8"))
    n_build_imgs = len(identity["references"])
    bank_config_label = f"dinov2_vits14_full80pct_{n_build_imgs}imgs_rot8_{BANK_CAT}"
    protocol_label = f"center224_d1_448_full80pct_{n_build_imgs}imgs_rot8"

    started_iso = W.now_iso()
    t_wall0 = time.perf_counter()

    model = W.load_local_dinov2(
        W.DINOV2_REPO, W.DINOV2_WEIGHTS, W.DINOV2_WEIGHTS_SHA,
        device="cpu", model_name="dinov2_vits14",
    )
    t_init0 = time.perf_counter()
    bank, bmeta = W.load_bank(cat_dir / "bank", identity)
    faiss.normalize_L2(bank)
    index = faiss.IndexFlatL2(bank.shape[1])
    index.add(bank)
    init_load_index_s = time.perf_counter() - t_init0

    for wi in range(2):
        wr = cat_only_rows[wi % len(cat_only_rows)]
        W.run_anomalydino_image(
            model, index, BANK_CAT, bmeta["bank_file_sha256"],
            W.DATA_ROOT / wr["category"] / wr["image"], wr["image"], protocol_label,
        )
    print(f"[{W.now_iso()}] resume init done ({init_load_index_s:.1f}s), warmup 2 ok", flush=True)

    raw_csv = OUT_DIR / f"raw_anomalydino_{BANK_CAT}_pytorch.csv"
    # Safety: verify existing rows before appending.
    with raw_csv.open("r", encoding="utf-8", newline="") as f:
        existing = list(csv.DictReader(f))
    assert len(existing) == 524, f"expected 524 existing rows, got {len(existing)}"
    r3 = {int(r["image_idx"]) for r in existing if r["round"] == "3"}
    assert r3 == set(range(160)), f"unexpected round-3 coverage: {sorted(r3)[:5]}...{sorted(r3)[-5:]}"

    r_started_iso = W.now_iso()
    r_loadavg_start = list(os.getloadavg())
    r_t0 = time.perf_counter()
    n_new = 0
    with raw_csv.open("a", encoding="utf-8", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=W.CSV_FIELDS)
        for idx in range(IDX_START, IDX_END):
            row = dev_rows[idx]
            if idx > 0 and idx % 20 == 0:
                power_guard.require_ac_online(f"e13fb-resume:{BANK_CAT}:r{ROUND}:idx{idx}", fast=True)
            rec, _ = W.run_anomalydino_image(
                model, index, BANK_CAT, bmeta["bank_file_sha256"],
                W.DATA_ROOT / row["category"] / row["image"], row["image"], protocol_label,
            )
            csv_row = {
                "method": "AnomalyDINO",
                "runtime": "pytorch",
                "bank_category": BANK_CAT,
                "bank_or_config": bank_config_label,
                "round": ROUND,
                "category": row["category"],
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
            writer.writerow(csv_row)
            n_new += 1
            f_csv.flush()
            print(f"[{W.now_iso()}] round 3 idx {idx} done: predict={rec['predict_stage_ms']:.1f}ms", flush=True)
    r_wall = time.perf_counter() - r_t0
    r_finished_iso = W.now_iso()
    r_loadavg_end = list(os.getloadavg())
    r_power_end = power_guard.require_ac_online(f"e13fb-resume:{BANK_CAT}:r{ROUND}:end")
    mem_final = W.read_mem_self()

    # Verify final CSV.
    with raw_csv.open("r", encoding="utf-8", newline="") as f:
        final_rows = list(csv.DictReader(f))
    assert len(final_rows) == 546, f"expected 546 rows, got {len(final_rows)}"
    r3_final = {int(r["image_idx"]) for r in final_rows if r["round"] == "3"}
    assert r3_final == set(range(182)), "round 3 incomplete after resume"

    # Update meta JSON.
    meta_path = OUT_DIR / f"meta_anomalydino_{BANK_CAT}_pytorch.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    round_rec = {
        "round": ROUND,
        "images_completed": IDX_END - IDX_START,
        "images_range": f"idx {IDX_START}-{IDX_END - 1}",
        "started_at": r_started_iso,
        "finished_at": r_finished_iso,
        "wall_seconds": round(r_wall, 3),
        "loadavg_start": r_loadavg_start,
        "loadavg_end": r_loadavg_end,
        "power_start": power_guard.require_ac_online(f"e13fb-resume:{BANK_CAT}:r{ROUND}:start"),
        "power_end": r_power_end,
        "resumed": True,
    }
    meta["rounds"].append(round_rec)
    meta["repeats_completed"] = 3
    meta["total_rows"] = len(final_rows)
    meta["finished_at"] = r_finished_iso
    meta["wall_seconds"] = round(sum(r["wall_seconds"] for r in meta["rounds"]), 3)
    meta["loadavg_end"] = r_loadavg_end
    meta["power_end"] = r_power_end
    meta["peak_memory_process"] = mem_final
    meta.setdefault("memory_timeline", []).append(
        {"stage": f"{BANK_CAT}:after_resume_round_3", **mem_final}
    )
    meta["resume"] = {
        "note": "Round 3 idx 160-181 completed by a resume run in a fresh process after the user stopped unit agy-e13fb at 22:29. Model and bank were reloaded, warmup 2 screw images, same protocol (4 threads, FAISS omp 1, AC online). wall_seconds is the sum of the three round walls and excludes the two init/load phases.",
        "resumed_at": started_iso,
        "init_load_and_index_seconds_resume": round(init_load_index_s, 3),
        "images": f"round 3 idx {IDX_START}-{IDX_END - 1}",
        "rows_before": 524,
        "rows_after": 546,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[{r_finished_iso}] RESUME_DONE screw round 3: +{n_new} rows, total {len(final_rows)}, VmHWM={mem_final['vmhwm_mib']:.2f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
