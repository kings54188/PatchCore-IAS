#!/usr/bin/env python3
"""E7 (P-D) Category x Mode Switching Load Latency & Peak Memory Benchmark.

Measures in clean isolated subprocesses (so VmHWM and ru_maxrss are uncontaminated):
  Part A1 (isolated bank+index cold load):
    For each of 5 categories x 2 modes (M0' & Bc(4)'), 3 repeats in fresh subprocesses:
    - bank_read_verify_ms: load_bank (bank.npy disk read + SHA-256 + validate)
    - faiss_fit_ms: NearestNeighbourScorer(FaissNN CPU) .fit([bank])
    - bank_plus_faiss_ms: total bank+index load
    - VmRSS, VmHWM (/proc/self/status), ru_maxrss (resource.getrusage)

  Part A2 (full cold FullShotPredictor load + 1 inference):
    For each of 5 categories x 2 modes, 3 repeats in fresh subprocesses:
    - full_cold_init_ms: FullShotPredictor(cat, backend='onnx', protocol=proto)
      (includes ORT session creation + weight SHA-256 + vendor verify + load_bank + FAISS fit)
    - VmRSS / VmHWM / ru_maxrss after init and after 1 real inference

  Part B (warm-process category x mode switch, matching app.py runtime):
    3 repeats (each in a fresh subprocess):
    - Warmup ORT session once, then sequentially switch across all 10 (category, protocol)
      pairs (dropping previous predictor reference + gc.collect() before loading next,
      matching app.py's single-slot state.predictor behavior)
    - Measure switch_load_ms, VmRSS, VmHWM, ru_maxrss

  Part C (all 5 categories x 2 modes simultaneously resident in one process):
    3 repeats (each in a fresh subprocess):
    - Load and retain all 10 FullShotPredictor instances simultaneously
    - Run 1 inference on each of the 10 resident predictors
    - Record step-by-step load_ms, VmRSS, VmHWM, ru_maxrss, and total peak memory vs MemTotal
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
VENV_PY = REPO_ROOT / ".venv-cpu" / "bin" / "python"
DATA_ROOT = REPO_ROOT / "datasets-mvtec"
OUT_DIR = Path(__file__).resolve().parent

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import power_guard  # noqa: E402

CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")
PROTOCOLS = ("center224", "four_window_agg2")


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


def get_machine_mem_info() -> dict[str, float]:
    out = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        for key in ("MemTotal", "MemAvailable", "SwapTotal"):
            if line.startswith(f"{key}:"):
                kib = int(line.split()[1])
                out[f"{key.lower()}_mib"] = round(kib / 1024.0, 2)
                out[f"{key.lower()}_gib"] = round(kib / (1024.0 * 1024.0), 3)
    return out


def first_dev_image(category: str) -> Path:
    dev = json.loads((REPO_ROOT / "splits/dev_182.json").read_text(encoding="utf-8"))["rows"]
    cat_rows = sorted([r for r in dev if r["category"] == category], key=lambda x: x["image"])
    return DATA_ROOT / category / cat_rows[0]["image"]


def worker_cold_bank(category: str, protocol: str) -> dict:
    if str(APP_SRC) not in sys.path:
        sys.path.insert(0, str(APP_SRC))
    vendor_dir = str(APP_ROOT / "third_party/patchcore-inspection/src")
    if vendor_dir not in sys.path:
        sys.path.insert(0, vendor_dir)

    from adrepro import system_inference as si
    from adrepro.m0_bank import load_bank
    from patchcore.common import FaissNN, NearestNeighbourScorer

    mem_before = read_mem_self()
    group = si.protocol_group_dir(category, protocol)
    identity = json.loads((group / "run_identity.json").read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    bank, meta = load_bank(group / "bank", identity)
    t1 = time.perf_counter()
    mem_after_bank = read_mem_self()

    scorer = NearestNeighbourScorer(n_nearest_neighbours=1, nn_method=FaissNN(False, 1))
    scorer.fit([bank])
    t2 = time.perf_counter()
    mem_after_faiss = read_mem_self()

    return {
        "category": category,
        "protocol": protocol,
        "bank_vectors": int(bank.shape[0]),
        "bank_bytes": int(bank.nbytes),
        "bank_mib": round(bank.nbytes / (1024.0 * 1024.0), 3),
        "bank_sha256": meta["bank_file_sha256"],
        "bank_read_verify_ms": (t1 - t0) * 1000.0,
        "faiss_fit_ms": (t2 - t1) * 1000.0,
        "bank_plus_faiss_ms": (t2 - t0) * 1000.0,
        "mem_before": mem_before,
        "mem_after_bank": mem_after_bank,
        "mem_after_faiss": mem_after_faiss,
    }


def worker_cold_full(category: str, protocol: str) -> dict:
    if str(APP_SRC) not in sys.path:
        sys.path.insert(0, str(APP_SRC))
    from PIL import Image
    from adrepro import system_inference as si

    mem_before = read_mem_self()
    t0 = time.perf_counter()
    pred = si.FullShotPredictor(category, backend="onnx", protocol=protocol)
    t1 = time.perf_counter()
    mem_after_init = read_mem_self()

    img_path = first_dev_image(category)
    with Image.open(img_path) as im:
        im.load()
        src = im.convert("RGB")
    if protocol == si.PROTOCOL_CENTER:
        pred.predict(src)
    else:
        pred.predict_four_window(src)
    mem_after_infer = read_mem_self()

    return {
        "category": category,
        "protocol": protocol,
        "bank_vectors": pred.bank_vectors,
        "bank_bytes": pred.bank_bytes,
        "bank_sha256": pred.bank_sha256,
        "full_cold_init_ms": (t1 - t0) * 1000.0,
        "predictor_load_seconds_ms": pred.load_seconds * 1000.0,
        "mem_before": mem_before,
        "mem_after_init": mem_after_init,
        "mem_after_infer": mem_after_infer,
    }


def worker_warm_switch() -> dict:
    if str(APP_SRC) not in sys.path:
        sys.path.insert(0, str(APP_SRC))
    from adrepro import system_inference as si

    # Warm ORT session via initial load then release predictor
    p0 = si.FullShotPredictor("metal_nut", backend="onnx", protocol=si.PROTOCOL_CENTER)
    del p0
    gc.collect()
    mem_after_warm_ort = read_mem_self()

    records = []
    for protocol in PROTOCOLS:
        for cat in CATEGORIES:
            t0 = time.perf_counter()
            pred = si.FullShotPredictor(cat, backend="onnx", protocol=protocol)
            t1 = time.perf_counter()
            mem_loaded = read_mem_self()
            records.append(
                {
                    "category": cat,
                    "protocol": protocol,
                    "switch_load_ms": (t1 - t0) * 1000.0,
                    "bank_vectors": pred.bank_vectors,
                    "vmrss_mib": mem_loaded["vmrss_mib"],
                    "vmhwm_mib": mem_loaded["vmhwm_mib"],
                    "ru_maxrss_mib": mem_loaded["ru_maxrss_mib"],
                }
            )
            del pred
            gc.collect()
    return {
        "mem_after_warm_ort": mem_after_warm_ort,
        "records": records,
        "mem_final": read_mem_self(),
    }


def worker_all10() -> dict:
    if str(APP_SRC) not in sys.path:
        sys.path.insert(0, str(APP_SRC))
    from PIL import Image
    from adrepro import system_inference as si

    mem_idle = read_mem_self()
    predictors: list[si.FullShotPredictor] = []
    steps = []
    t_total0 = time.perf_counter()
    for protocol in PROTOCOLS:
        for cat in CATEGORIES:
            t0 = time.perf_counter()
            pred = si.FullShotPredictor(cat, backend="onnx", protocol=protocol)
            t1 = time.perf_counter()
            predictors.append(pred)
            m = read_mem_self()
            steps.append(
                {
                    "step": len(predictors),
                    "category": cat,
                    "protocol": protocol,
                    "bank_vectors": pred.bank_vectors,
                    "bank_mib": round(pred.bank_bytes / (1024.0 * 1024.0), 3),
                    "load_ms": (t1 - t0) * 1000.0,
                    "vmrss_mib": m["vmrss_mib"],
                    "vmhwm_mib": m["vmhwm_mib"],
                    "ru_maxrss_mib": m["ru_maxrss_mib"],
                }
            )
    total_load_ms = (time.perf_counter() - t_total0) * 1000.0
    mem_after_all10_load = read_mem_self()

    # Run 1 real inference on every resident predictor to measure active peak memory
    for pred in predictors:
        img_path = first_dev_image(pred.category)
        with Image.open(img_path) as im:
            im.load()
            src = im.convert("RGB")
        if pred.protocol == si.PROTOCOL_CENTER:
            pred.predict(src)
        else:
            pred.predict_four_window(src)
    mem_after_all10_infer = read_mem_self()

    return {
        "mem_idle": mem_idle,
        "total_load_ms": total_load_ms,
        "steps": steps,
        "mem_after_all10_load": mem_after_all10_load,
        "mem_after_all10_infer": mem_after_all10_infer,
    }


def run_worker(mode: str, category: str = "", protocol: str = "") -> dict:
    cmd = [str(VENV_PY), str(Path(__file__).resolve()), "--worker", mode]
    if category:
        cmd += ["--category", category]
    if protocol:
        cmd += ["--protocol", protocol]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    out = subprocess.check_output(cmd, cwd=str(REPO_ROOT), env=env, text=True)
    return json.loads(out.strip().splitlines()[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--worker", choices=("cold_bank", "cold_full", "warm_switch", "all10"), default=None)
    ap.add_argument("--category", default="")
    ap.add_argument("--protocol", default="")
    args = ap.parse_args()

    if args.worker == "cold_bank":
        print(json.dumps(worker_cold_bank(args.category, args.protocol)))
        return 0
    if args.worker == "cold_full":
        print(json.dumps(worker_cold_full(args.category, args.protocol)))
        return 0
    if args.worker == "warm_switch":
        print(json.dumps(worker_warm_switch()))
        return 0
    if args.worker == "all10":
        print(json.dumps(worker_all10()))
        return 0

    started_iso = now_iso()
    loadavg_start = list(os.getloadavg())
    t0 = time.perf_counter()
    mem_info = get_machine_mem_info()
    power_start = power_guard.require_ac_online("switch_memory:start")
    stage_telemetry: list[dict] = []

    print(
        f"[{started_iso}] Starting E7 switch & memory benchmark (repeats={args.repeats}), "
        f"MemTotal={mem_info.get('memtotal_gib')} GiB, AC={power_start['ac_online']} "
        f"(bat={power_start['battery_capacity_pct']}%), loadavg={loadavg_start}",
        flush=True,
    )

    cold_bank_rows = []
    cold_full_rows = []
    for proto in PROTOCOLS:
        for cat in CATEGORIES:
            stage_telemetry.append(power_guard.require_ac_online(f"switch_memory:cold:{proto}:{cat}:start"))
            for rep in range(1, args.repeats + 1):
                power_guard.require_ac_online(f"switch_memory:cold:{proto}:{cat}:rep{rep}", fast=True)
                cb = run_worker("cold_bank", cat, proto)
                cb["repeat"] = rep
                cold_bank_rows.append(cb)

                cf = run_worker("cold_full", cat, proto)
                cf["repeat"] = rep
                cold_full_rows.append(cf)
            stage_telemetry.append(power_guard.require_ac_online(f"switch_memory:cold:{proto}:{cat}:end"))
            sub_cb = [r["bank_plus_faiss_ms"] for r in cold_bank_rows if r["category"] == cat and r["protocol"] == proto]
            sub_cf = [r["full_cold_init_ms"] for r in cold_full_rows if r["category"] == cat and r["protocol"] == proto]
            sub_hwm = [r["mem_after_infer"]["vmhwm_mib"] for r in cold_full_rows if r["category"] == cat and r["protocol"] == proto]
            print(
                f"[{now_iso()}] COLD | {proto:16s} | {cat:10s} | "
                f"bank+faiss={[round(x,1) for x in sub_cb]} ms | "
                f"full_init={[round(x,1) for x in sub_cf]} ms | "
                f"vmhwm={[round(x,1) for x in sub_hwm]} MiB",
                flush=True,
            )

    warm_switch_runs = []
    for rep in range(1, args.repeats + 1):
        stage_telemetry.append(power_guard.require_ac_online(f"switch_memory:warm_switch:rep{rep}:start"))
        ws = run_worker("warm_switch")
        ws["repeat"] = rep
        warm_switch_runs.append(ws)
        stage_telemetry.append(power_guard.require_ac_online(f"switch_memory:warm_switch:rep{rep}:end"))
    print(f"[{now_iso()}] WARM_SWITCH completed ({args.repeats} repeats)", flush=True)

    all10_runs = []
    for rep in range(1, args.repeats + 1):
        stage_telemetry.append(power_guard.require_ac_online(f"switch_memory:all10:rep{rep}:start"))
        a10 = run_worker("all10")
        a10["repeat"] = rep
        all10_runs.append(a10)
        stage_telemetry.append(power_guard.require_ac_online(f"switch_memory:all10:rep{rep}:end"))
        print(
            f"[{now_iso()}] ALL10 rep={rep}: total_load={a10['total_load_ms']:.1f} ms | "
            f"after_load rss={a10['mem_after_all10_load']['vmrss_mib']:.1f} / hwm={a10['mem_after_all10_load']['vmhwm_mib']:.1f} MiB | "
            f"after_infer rss={a10['mem_after_all10_infer']['vmrss_mib']:.1f} / hwm={a10['mem_after_all10_infer']['vmhwm_mib']:.1f} MiB",
            flush=True,
        )

    power_end = power_guard.require_ac_online("switch_memory:end")
    finished_iso = now_iso()
    loadavg_end = list(os.getloadavg())
    wall_s = time.perf_counter() - t0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Write flat CSVs for easy audit
    cb_csv = OUT_DIR / "switch_memory_cold_bank.csv"
    with cb_csv.open("w", newline="", encoding="utf-8") as fh:
        fields = [
            "protocol", "category", "repeat", "bank_vectors", "bank_mib",
            "bank_read_verify_ms", "faiss_fit_ms", "bank_plus_faiss_ms",
            "after_bank_vmrss_mib", "after_faiss_vmrss_mib", "after_faiss_vmhwm_mib", "after_faiss_ru_maxrss_mib",
            "full_cold_init_ms", "full_init_vmrss_mib", "full_init_vmhwm_mib",
            "full_infer_vmrss_mib", "full_infer_vmhwm_mib", "full_infer_ru_maxrss_mib",
        ]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for cb, cf in zip(cold_bank_rows, cold_full_rows, strict=True):
            w.writerow(
                {
                    "protocol": cb["protocol"],
                    "category": cb["category"],
                    "repeat": cb["repeat"],
                    "bank_vectors": cb["bank_vectors"],
                    "bank_mib": cb["bank_mib"],
                    "bank_read_verify_ms": cb["bank_read_verify_ms"],
                    "faiss_fit_ms": cb["faiss_fit_ms"],
                    "bank_plus_faiss_ms": cb["bank_plus_faiss_ms"],
                    "after_bank_vmrss_mib": cb["mem_after_bank"]["vmrss_mib"],
                    "after_faiss_vmrss_mib": cb["mem_after_faiss"]["vmrss_mib"],
                    "after_faiss_vmhwm_mib": cb["mem_after_faiss"]["vmhwm_mib"],
                    "after_faiss_ru_maxrss_mib": cb["mem_after_faiss"]["ru_maxrss_mib"],
                    "full_cold_init_ms": cf["full_cold_init_ms"],
                    "full_init_vmrss_mib": cf["mem_after_init"]["vmrss_mib"],
                    "full_init_vmhwm_mib": cf["mem_after_init"]["vmhwm_mib"],
                    "full_infer_vmrss_mib": cf["mem_after_infer"]["vmrss_mib"],
                    "full_infer_vmhwm_mib": cf["mem_after_infer"]["vmhwm_mib"],
                    "full_infer_ru_maxrss_mib": cf["mem_after_infer"]["ru_maxrss_mib"],
                }
            )

    a10_csv = OUT_DIR / "switch_memory_all10.csv"
    with a10_csv.open("w", newline="", encoding="utf-8") as fh:
        fields = ["repeat", "step", "protocol", "category", "bank_vectors", "bank_mib", "load_ms", "vmrss_mib", "vmhwm_mib", "ru_maxrss_mib"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for run in all10_runs:
            for st in run["steps"]:
                row = {"repeat": run["repeat"], **st}
                w.writerow(row)

    out_json = OUT_DIR / "switch_memory_raw.json"
    all_ac_ok = (
        power_start["ac_online"] == 1
        and power_end["ac_online"] == 1
        and all(t["ac_online"] == 1 for t in stage_telemetry)
    )
    payload = {
        "schema": "exp12-e7-switch-memory-v2-ac",
        "power_mode": "ac_online_verified" if all_ac_ok else "UNVERIFIED",
        "ac_online_all_verified": all_ac_ok,
        "repeats": args.repeats,
        "machine_memory": mem_info,
        "started_at": started_iso,
        "finished_at": finished_iso,
        "wall_seconds": round(wall_s, 3),
        "loadavg_start": loadavg_start,
        "loadavg_end": loadavg_end,
        "power_telemetry_start": power_start,
        "power_telemetry_end": power_end,
        "stage_telemetry": stage_telemetry,
        "cold_bank_runs": cold_bank_rows,
        "cold_full_runs": cold_full_rows,
        "warm_switch_runs": warm_switch_runs,
        "all10_runs": all10_runs,
    }
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{finished_iso}] DONE switch & memory benchmark -> {out_json.relative_to(REPO_ROOT)} (wall={wall_s:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
