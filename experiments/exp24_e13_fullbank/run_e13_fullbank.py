#!/usr/bin/env python3
"""Orchestrator for E13 full-bank AnomalyDINO memory probes and dev_182 x 3 rounds timing."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
VENV_PY = REPO_ROOT / ".venv-cpu" / "bin" / "python"
WORKER = OUT_DIR / "bench_e13_fullbank_worker.py"
E7_DIR = REPO_ROOT / "experiments" / "exp12_e7_perf"

if str(E7_DIR) not in sys.path:
    sys.path.insert(0, str(E7_DIR))
import power_guard  # noqa: E402

TARGET_CATEGORIES = ("screw", "metal_nut")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def run_worker(args: list[str], *, stream: bool = False) -> str:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    if stream:
        proc = subprocess.Popen(
            [str(VENV_PY), str(WORKER), *args],
            cwd=str(REPO_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines: list[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            print(line, end="", flush=True)
        rc = proc.wait()
        out = "".join(lines)
        if rc != 0:
            raise RuntimeError(f"Worker failed ({rc}) args={args}:\n{out}")
        return out

    proc = subprocess.run(
        [str(VENV_PY), str(WORKER), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker failed ({proc.returncode}) args={args}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def run_mem_probes(categories: tuple[str, ...], trials: int) -> None:
    mem_csv_path = OUT_DIR / "peak_memory_records.csv"
    existing_rows: list[dict] = []
    if mem_csv_path.is_file():
        with mem_csv_path.open("r", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))

    # Keep rows not belonging to the (single_category_isolated, cat) being re-measured
    kept = [
        r for r in existing_rows
        if not (r["scope"] == "single_category_isolated" and r["category"] in categories)
    ]

    new_rows: list[dict] = []
    for cat in categories:
        for trial in range(1, trials + 1):
            t0 = datetime.now(timezone.utc).astimezone()
            out = run_worker(
                [
                    "--mode", "mem_probe",
                    "--category", cat,
                    "--warmup", "2",
                    "--trial", str(trial),
                ]
            )
            last_line = [ln for ln in out.splitlines() if ln.strip().startswith("{")][-1]
            rec = json.loads(last_line)
            t1 = datetime.now(timezone.utc).astimezone()
            row = {
                "scope": "single_category_isolated",
                "method": rec["method"],
                "runtime": rec["runtime"],
                "category": rec["category"],
                "trial": str(trial),
                "warmup": str(rec["warmup"]),
                "cold_init_ms": str(rec["cold_init_ms"]),
                "vmrss_after_init_mib": str(round(rec["mem_after_init"]["vmrss_mib"], 3)),
                "vmhwm_after_init_mib": str(round(rec["mem_after_init"]["vmhwm_mib"], 3)),
                "ru_maxrss_after_init_mib": str(round(rec["mem_after_init"]["ru_maxrss_mib"], 3)),
                "vmrss_after_infer_mib": str(round(rec["mem_after_infer"]["vmrss_mib"], 3)),
                "vmhwm_after_infer_mib": str(round(rec["mem_after_infer"]["vmhwm_mib"], 3)),
                "ru_maxrss_after_infer_mib": str(round(rec["mem_after_infer"]["ru_maxrss_mib"], 3)),
                "probe_wall_seconds": str(round((t1 - t0).total_seconds(), 3)),
            }
            new_rows.append(row)
            print(
                f"[{now_iso()}] mem_probe {cat} trial {trial}/{trials}: "
                f"init={rec['cold_init_ms']:.1f}ms, VmHWM={rec['mem_after_infer']['vmhwm_mib']:.2f} MiB, "
                f"wall={(t1 - t0).total_seconds():.1f}s",
                flush=True,
            )

    all_rows = kept + new_rows
    fields = list(all_rows[0].keys())
    with mem_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(all_rows)


def record_full_process_mem(cat: str) -> None:
    meta = json.loads((OUT_DIR / f"meta_anomalydino_{cat}_pytorch.json").read_text(encoding="utf-8"))
    pm = meta["peak_memory_process"]
    mem_csv_path = OUT_DIR / "peak_memory_records.csv"
    rows: list[dict] = []
    if mem_csv_path.is_file():
        with mem_csv_path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    rows = [
        r for r in rows
        if not (r["scope"] == "full_dev182_3rounds_process" and r["category"] == cat)
    ]
    rows.append(
        {
            "scope": "full_dev182_3rounds_process",
            "method": meta["method"],
            "runtime": meta["runtime"],
            "category": cat,
            "trial": "1",
            "warmup": str(meta["warmup_per_cat"]),
            "cold_init_ms": str(round(meta["init_load_and_index_seconds"] * 1000.0, 3)),
            "vmrss_after_init_mib": "",
            "vmhwm_after_init_mib": "",
            "ru_maxrss_after_init_mib": "",
            "vmrss_after_infer_mib": str(round(pm["vmrss_mib"], 3)),
            "vmhwm_after_infer_mib": str(round(pm["vmhwm_mib"], 3)),
            "ru_maxrss_after_infer_mib": str(round(pm["ru_maxrss_mib"], 3)),
            "probe_wall_seconds": str(meta["wall_seconds"]),
        }
    )
    fields = list(rows[0].keys())
    with mem_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=("mem_probe", "timing", "all"), required=True)
    ap.add_argument("--category", choices=("screw", "metal_nut", "both"), default="both")
    ap.add_argument("--mem-trials", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    cats = TARGET_CATEGORIES if args.category == "both" else (args.category,)
    power_guard.require_ac_online(f"e13fb:orchestrator:{args.phase}:start")

    if args.phase in ("mem_probe", "all"):
        run_mem_probes(cats, args.mem_trials)

    if args.phase in ("timing", "all"):
        for cat in cats:
            print(f"[{now_iso()}] Starting timing worker: {cat} (dev_182 x {args.repeats} rounds, warmup={args.warmup})...", flush=True)
            run_worker(
                [
                    "--mode", "timing",
                    "--category", cat,
                    "--repeats", str(args.repeats),
                    "--warmup", str(args.warmup),
                ],
                stream=True,
            )
            record_full_process_mem(cat)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
