#!/usr/bin/env python3
"""E7 (P-D) Real HTTP End-to-End Benchmark via app/system/app.py (/api/detect).

Spawns an unmodified uvicorn server pointing at a temporary PATCHCORE_DATA_DIR
with PATCHCORE_BACKEND=onnx. Sends real single-image multipart POST /api/detect
requests (with JSON response parsing) for 30 deterministic images per category
(150 images total from holdout_421) across 3 continuous repeats per mode.

Also measures a small controlled micro-breakdown of HTTP-side overhead
(decode_image, render_heatmap, persist 4 PNGs + SQLite WAL) in a temp dir
so the difference vs function-level E2E is quantitatively explained.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import httpx
import numpy as np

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

CSV_FIELDS = [
    "dataset",
    "protocol",
    "bank_id",
    "category",
    "repeat",
    "sample_idx",
    "image",
    "label",
    "http_e2e_ms",
    "server_inference_ms",
    "http_minus_server_inf_ms",
    "score",
    "threshold",
    "result",
    "backend",
    "bank_sha256",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_proc_rss_mib(pid: int) -> dict[str, float]:
    status = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    out: dict[str, float] = {}
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            out["vmhwm_mib"] = float(line.split()[1]) / 1024.0
        elif line.startswith("VmRSS:"):
            out["vmrss_mib"] = float(line.split()[1]) / 1024.0
    return out


def wait_server(base_url: str, timeout_s: float = 30.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/health", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.2)
    raise RuntimeError(f"Server did not become healthy at {base_url}")


def safe_cleanup_tempdir(path: Path) -> None:
    s = str(path.resolve())
    if not s or not s.startswith("/tmp/e7_http_bench_"):
        raise RuntimeError(f"Refusing to remove unexpected directory: {s}")
    shutil.rmtree(s, ignore_errors=True)


def select_deterministic_subset(rows_all: list[dict], per_cat: int) -> dict[str, list[dict]]:
    selected: dict[str, list[dict]] = {}
    for cat in CATEGORIES:
        cat_rows = sorted([r for r in rows_all if r["category"] == cat], key=lambda x: x["image"])
        if len(cat_rows) < per_cat:
            raise ValueError(f"Category {cat} has only {len(cat_rows)} < {per_cat} images")
        idx = np.linspace(0, len(cat_rows) - 1, per_cat, dtype=int)
        if len(set(idx.tolist())) != per_cat:
            raise RuntimeError(f"Non-unique indices for {cat}")
        selected[cat] = [cat_rows[i] for i in idx.tolist()]
    return selected


def measure_http_overhead_breakdown(selected: dict[str, list[dict]]) -> dict:
    """Measure decode_image, render_heatmap, and persist (4 PNG + SQLite WAL) separately in a temp dir."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="e7_http_bench_ovh_"))
    try:
        env_backup = os.environ.get("PATCHCORE_DATA_DIR")
        os.environ["PATCHCORE_DATA_DIR"] = str(tmp_dir)
        for p in (str(APP_SRC), str(APP_ROOT)):
            if p not in sys.path:
                sys.path.insert(0, p)
        import importlib
        import system.app as app_mod

        importlib.reload(app_mod)
        from adrepro.system_inference import FullShotPredictor

        breakdown = {}
        for proto in PROTOCOLS:
            dec_ms_list, heat_ms_list, persist_ms_list = [], [], []
            for cat in CATEGORIES:
                row = selected[cat][0]
                img_path = DATA_ROOT / cat / row["image"]
                raw = img_path.read_bytes()
                pred = FullShotPredictor(cat, backend="onnx", protocol=proto)
                t0 = time.perf_counter()
                source = app_mod.decode_image(raw, "image/png")
                t1 = time.perf_counter()
                if proto == "center224":
                    canvas, stages = pred.predict(source)
                else:
                    canvas, stages = pred.predict_four_window(source)
                t2 = time.perf_counter()
                heatmap, overlay = app_mod.render_heatmap(canvas, stages["smoothed"])
                t3 = time.perf_counter()
                app_mod.persist(
                    cat,
                    proto,
                    float(stages["image_score"]),
                    "normal",
                    1.0,
                    "dev_p95",
                    t2 - t1,
                    "onnx",
                    pred.bank_sha256,
                    (source, canvas, heatmap, overlay),
                )
                t4 = time.perf_counter()
                dec_ms_list.append((t1 - t0) * 1000.0)
                heat_ms_list.append((t3 - t2) * 1000.0)
                persist_ms_list.append((t4 - t3) * 1000.0)
            breakdown[proto] = {
                "n_samples": len(CATEGORIES),
                "decode_image_mean_ms": round(float(np.mean(dec_ms_list)), 3),
                "render_heatmap_mean_ms": round(float(np.mean(heat_ms_list)), 3),
                "persist_4png_sqlite_mean_ms": round(float(np.mean(persist_ms_list)), 3),
                "sum_overhead_mean_ms": round(
                    float(np.mean(dec_ms_list) + np.mean(heat_ms_list) + np.mean(persist_ms_list)), 3
                ),
            }
        if env_backup is None:
            os.environ.pop("PATCHCORE_DATA_DIR", None)
        else:
            os.environ["PATCHCORE_DATA_DIR"] = env_backup
        return breakdown
    finally:
        safe_cleanup_tempdir(tmp_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-cat", type=int, default=30)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dryrun", action="store_true")
    args = ap.parse_args()

    split_path = REPO_ROOT / "splits" / "holdout_421.json"
    rows_all = json.loads(split_path.read_text(encoding="utf-8"))["rows"]
    banks_cfg = json.loads((REPO_ROOT / "results/final/banks_config.json").read_text(encoding="utf-8"))
    selected = select_deterministic_subset(rows_all, args.per_cat)

    out_csv = OUT_DIR / ("_dryrun_http_e2e_raw.csv" if args.dryrun else "http_e2e_raw.csv")
    out_meta = OUT_DIR / ("_dryrun_http_e2e_meta.json" if args.dryrun else "http_e2e_meta.json")

    started_iso = now_iso()
    loadavg_start = list(os.getloadavg())
    t_wall0 = time.perf_counter()
    power_start = power_guard.require_ac_online("http_e2e:start")
    repeat_telemetry: list[dict] = []

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="e7_http_bench_srv_"))

    env = os.environ.copy()
    env["PATCHCORE_DATA_DIR"] = str(tmp_dir)
    env["PATCHCORE_BACKEND"] = "onnx"
    env["PYTHONPATH"] = f"{APP_SRC}:{APP_ROOT}"
    env["CUDA_VISIBLE_DEVICES"] = ""

    proc = subprocess.Popen(
        [
            str(VENV_PY),
            "-m",
            "uvicorn",
            "system.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(APP_ROOT),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    all_rows: list[dict] = []
    rss_snapshots: dict[str, dict[str, float]] = {}
    health_info: dict = {}

    try:
        health_info = wait_server(base_url)
        if health_info.get("backend") != "onnx":
            raise RuntimeError(f"Expected onnx backend, got {health_info}")
        rss_snapshots["idle"] = read_proc_rss_mib(proc.pid)
        print(
            f"[{started_iso}] HTTP server ready on {base_url} (pid={proc.pid}, idle_rss={rss_snapshots['idle']}), "
            f"per_cat={args.per_cat}, repeats={args.repeats}, loadavg={loadavg_start}",
            flush=True,
        )

        with httpx.Client(timeout=120.0) as client:
            for proto in PROTOCOLS:
                slot = "center" if proto == "center224" else "four_window"
                bank_id = banks_cfg[slot]["bank_id"]

                for cat in CATEGORIES:
                    expected_sha = banks_cfg[slot]["categories"][cat]["bank_npy_sha256"]
                    cat_items = selected[cat]
                    # Pre-read file bytes so disk read of client upload does not add random stall,
                    # OR read from disk per request? Wait: let's read file bytes inside the request loop
                    # before timer? Actually in real HTTP benchmark, reading file into bytes before POST
                    # isolates HTTP client->server->JSON roundtrip (same as exp1_online_dual_mode_http.py!).
                    raw_map = {
                        r["image"]: (DATA_ROOT / cat / r["image"]).read_bytes()
                        for r in cat_items
                    }

                    # 1 warmup call to load category+protocol bank and warm ORT/FAISS caches
                    first_img = cat_items[0]["image"]
                    w = client.post(
                        f"{base_url}/api/detect",
                        data={
                            "category": cat,
                            "mode": proto,
                            "use_threshold": "true",
                            "threshold_mode": "reference",
                        },
                        files={"image": (Path(first_img).name, raw_map[first_img], "image/png")},
                    )
                    if w.status_code != 200:
                        raise RuntimeError(f"Warmup failed {cat}/{proto}: {w.status_code} {w.text}")
                    w_rec = w.json()
                    if w_rec.get("bank_sha256") != expected_sha or w_rec.get("backend") != "onnx":
                        raise RuntimeError(f"Warmup bank/backend mismatch: {w_rec}")

                    cat_t0 = time.perf_counter()
                    rep_e2e_means = []
                    rep_inf_means = []

                    for rep in range(1, args.repeats + 1):
                        rep_start_tel = power_guard.require_ac_online(f"http_e2e:{proto}:{cat}:rep{rep}:start")
                        r_e2e, r_inf = [], []
                        for sidx, row in enumerate(cat_items):
                            rel_img = row["image"]
                            raw_bytes = raw_map[rel_img]
                            t0 = time.perf_counter()
                            resp = client.post(
                                f"{base_url}/api/detect",
                                data={
                                    "category": cat,
                                    "mode": proto,
                                    "use_threshold": "true",
                                    "threshold_mode": "reference",
                                },
                                files={"image": (Path(rel_img).name, raw_bytes, "image/png")},
                            )
                            if resp.status_code != 200:
                                raise RuntimeError(f"POST /api/detect failed: {resp.status_code} {resp.text}")
                            rec = resp.json()
                            t1 = time.perf_counter()
                            power_guard.require_ac_online(f"http_e2e:{proto}:{cat}:rep{rep}:img{sidx}", fast=True)

                            http_e2e_ms = (t1 - t0) * 1000.0
                            srv_inf_ms = float(rec["inference_seconds"]) * 1000.0
                            r_e2e.append(http_e2e_ms)
                            r_inf.append(srv_inf_ms)
                            all_rows.append(
                                {
                                    "dataset": "holdout421_sub150",
                                    "protocol": proto,
                                    "bank_id": bank_id,
                                    "category": cat,
                                    "repeat": rep,
                                    "sample_idx": sidx,
                                    "image": rel_img,
                                    "label": int(row["label"]),
                                    "http_e2e_ms": http_e2e_ms,
                                    "server_inference_ms": srv_inf_ms,
                                    "http_minus_server_inf_ms": http_e2e_ms - srv_inf_ms,
                                    "score": float(rec["score"]),
                                    "threshold": float(rec["threshold"]),
                                    "result": rec["result"],
                                    "backend": rec["backend"],
                                    "bank_sha256": rec["bank_sha256"],
                                }
                            )
                        rep_end_tel = power_guard.require_ac_online(f"http_e2e:{proto}:{cat}:rep{rep}:end")
                        repeat_telemetry.append(
                            {
                                "protocol": proto,
                                "category": cat,
                                "repeat": rep,
                                "n_images": len(cat_items),
                                "start": rep_start_tel,
                                "end": rep_end_tel,
                            }
                        )
                        rep_e2e_means.append(round(float(np.mean(r_e2e)), 2))
                        rep_inf_means.append(round(float(np.mean(r_inf)), 2))

                    print(
                        f"[{now_iso()}] HTTP | {proto:16s} | {cat:10s} (n={len(cat_items):2d} x {args.repeats}) "
                        f"http_e2e_mean={rep_e2e_means} ms | srv_inf_mean={rep_inf_means} ms | "
                        f"wall={time.perf_counter() - cat_t0:.1f}s",
                        flush=True,
                    )
                rss_snapshots[f"after_{proto}"] = read_proc_rss_mib(proc.pid)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        safe_cleanup_tempdir(tmp_dir)

    overhead_breakdown = measure_http_overhead_breakdown(selected)
    power_end = power_guard.require_ac_online("http_e2e:end")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(all_rows)

    finished_iso = now_iso()
    loadavg_end = list(os.getloadavg())
    wall_total_s = time.perf_counter() - t_wall0
    all_ac_ok = (
        power_start["ac_online"] == 1
        and power_end["ac_online"] == 1
        and all(rt["start"]["ac_online"] == 1 and rt["end"]["ac_online"] == 1 for rt in repeat_telemetry)
    )

    meta = {
        "schema": "exp12-e7-http-e2e-meta-v2-ac",
        "power_mode": "ac_online_verified" if all_ac_ok else "UNVERIFIED",
        "ac_online_all_verified": all_ac_ok,
        "per_cat": args.per_cat,
        "total_unique_images": args.per_cat * len(CATEGORIES),
        "repeats": args.repeats,
        "total_requests": len(all_rows),
        "selection_policy": "deterministic evenly-spaced linspace over image-path-sorted holdout_421 per category (label-blind)",
        "selected_images": {c: [r["image"] for r in selected[c]] for c in CATEGORIES},
        "server_health": health_info,
        "server_rss_snapshots_mib": rss_snapshots,
        "overhead_micro_breakdown": overhead_breakdown,
        "power_telemetry_start": power_start,
        "power_telemetry_end": power_end,
        "repeat_telemetry": repeat_telemetry,
        "started_at": started_iso,
        "finished_at": finished_iso,
        "wall_seconds": round(wall_total_s, 3),
        "loadavg_start": loadavg_start,
        "loadavg_end": loadavg_end,
        "output_csv": str(out_csv.relative_to(REPO_ROOT)),
    }
    out_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{finished_iso}] DONE HTTP E2E: {len(all_rows)} rows -> {out_csv.relative_to(REPO_ROOT)} "
        f"(wall={wall_total_s:.1f}s, loadavg_end={loadavg_end})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
