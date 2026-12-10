#!/usr/bin/env python3
"""E9 (P-D) Concurrency Verification for Four-Window Mode (four_window_agg2 / Bc(4)').

Starts an unmodified uvicorn server (same startup & request payload convention as E7
bench_http_e2e.py) backed by a temporary PATCHCORE_DATA_DIR and PATCHCORE_BACKEND=onnx.

Procedure:
1. Verify initial GET /api/health returns 200 with expected payload.
2. Measure single-request HTTP baseline (1 warmup per category + 1 timed request per image)
   on 6 deterministic dev_182 images across 3 categories (grid, metal_nut, screw).
3. Run 4 concurrency groups x 3 rounds (12 rounds, 24 concurrent POST /api/detect calls):
   - same_cat_grid:        grid good/008 + grid bent/002
   - same_cat_metal_nut:   metal_nut good/000 + metal_nut bent/005
   - same_cat_screw:       screw good/003 + screw manipulated_front/000
   - cross_cat_grid_screw: grid bent/002 + screw manipulated_front/000 (bank reload under concurrency)
   In each round, two threads inside the same process synchronize at a threading.Barrier(2)
   and fire POST /api/detect simultaneously. While both requests are in-flight (+350 ms after
   barrier release), a probe calls GET /api/health; after both requests complete, another
   GET /api/health is called.
4. Verify score parity (max_abs_diff vs live single-request HTTP baseline and vs exp10 CSV),
   HTTP 200 status, bank_sha256, backend, protocol, result consistency, health endpoint
   responsiveness, and inspect full server.log for any warnings/errors/exceptions.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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

sys.path.insert(0, str(REPO_ROOT / "experiments" / "exp12_e7_perf"))
import power_guard  # noqa: E402

PROTOCOL = "four_window_agg2"
EXPECTED_BACKEND = "onnx"
REPEATS = 3
HEALTH_PROBE_DELAY_S = 0.35
HTTP_TIMEOUT_S = 120.0

# Deterministic dev_182 selection: path-sorted first normal + first anomaly for 3 categories
TEST_IMAGES = [
    {"category": "grid", "image": "test/good/008.png"},
    {"category": "grid", "image": "test/bent/002.png"},
    {"category": "metal_nut", "image": "test/good/000.png"},
    {"category": "metal_nut", "image": "test/bent/005.png"},
    {"category": "screw", "image": "test/good/003.png"},
    {"category": "screw", "image": "test/manipulated_front/000.png"},
]

CONCURRENCY_GROUPS = [
    {
        "group_id": "same_cat_grid",
        "kind": "same_category",
        "warmup_category": "grid",
        "pair": [
            ("grid", "test/good/008.png"),
            ("grid", "test/bent/002.png"),
        ],
    },
    {
        "group_id": "same_cat_metal_nut",
        "kind": "same_category",
        "warmup_category": "metal_nut",
        "pair": [
            ("metal_nut", "test/good/000.png"),
            ("metal_nut", "test/bent/005.png"),
        ],
    },
    {
        "group_id": "same_cat_screw",
        "kind": "same_category",
        "warmup_category": "screw",
        "pair": [
            ("screw", "test/good/003.png"),
            ("screw", "test/manipulated_front/000.png"),
        ],
    },
    {
        "group_id": "cross_cat_grid_screw",
        "kind": "cross_category_reload",
        "warmup_category": "grid",
        "pair": [
            ("grid", "test/bent/002.png"),
            ("screw", "test/manipulated_front/000.png"),
        ],
    },
]

PER_REQ_FIELDS = [
    "phase",
    "group_id",
    "group_kind",
    "round",
    "worker_slot",
    "category",
    "image",
    "label",
    "defect_type",
    "status_code",
    "ok",
    "error",
    "t_start_rel_ms",
    "t_end_rel_ms",
    "http_e2e_ms",
    "server_inference_ms",
    "http_minus_server_inf_ms",
    "score",
    "baseline_single_score",
    "abs_diff_vs_single",
    "exp10_ref_score",
    "abs_diff_vs_exp10",
    "threshold",
    "result",
    "result_matches_single",
    "protocol",
    "backend",
    "bank_sha256",
    "bank_sha256_ok",
    "record_id",
]

PER_ROUND_FIELDS = [
    "group_id",
    "group_kind",
    "round",
    "req0_cat",
    "req0_image",
    "req0_status",
    "req0_http_ms",
    "req0_srv_inf_ms",
    "req0_score",
    "req0_abs_diff_single",
    "req1_cat",
    "req1_image",
    "req1_status",
    "req1_http_ms",
    "req1_srv_inf_ms",
    "req1_score",
    "req1_abs_diff_single",
    "round_wall_ms",
    "round_max_abs_diff_single",
    "health_during_start_rel_ms",
    "health_during_end_rel_ms",
    "health_during_status",
    "health_during_ms",
    "health_during_body_ok",
    "both_reqs_in_flight_at_health_start",
    "health_during_finished_before_both_done",
    "health_after_status",
    "health_after_ms",
    "health_after_body_ok",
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
            out["vmhwm_mib"] = round(float(line.split()[1]) / 1024.0, 2)
        elif line.startswith("VmRSS:"):
            out["vmrss_mib"] = round(float(line.split()[1]) / 1024.0, 2)
    return out


def safe_cleanup_tempdir(path: Path) -> None:
    resolved = str(path.resolve())
    if not resolved or not resolved.startswith("/tmp/e9_concurrency_srv_"):
        raise RuntimeError(f"Refusing to remove unexpected directory: {resolved!r}")
    shutil.rmtree(resolved, ignore_errors=True)


def check_health_body(body: object) -> bool:
    return (
        isinstance(body, dict)
        and body.get("status") == "ok"
        and body.get("device") == "cpu"
        and body.get("backend") == EXPECTED_BACKEND
        and isinstance(body.get("available_backends"), list)
        and EXPECTED_BACKEND in body.get("available_backends", [])
    )


def call_health(base_url: str, timeout_s: float = 10.0) -> dict:
    t0 = time.perf_counter()
    try:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.get(f"{base_url}/api/health")
        t1 = time.perf_counter()
        body = None
        try:
            body = resp.json()
        except Exception:
            body = resp.text
        return {
            "status_code": resp.status_code,
            "latency_ms": (t1 - t0) * 1000.0,
            "body": body,
            "body_ok": resp.status_code == 200 and check_health_body(body),
            "error": None,
            "t_start": t0,
            "t_end": t1,
        }
    except Exception as exc:
        t1 = time.perf_counter()
        return {
            "status_code": None,
            "latency_ms": (t1 - t0) * 1000.0,
            "body": None,
            "body_ok": False,
            "error": repr(exc),
            "t_start": t0,
            "t_end": t1,
        }


def wait_server(base_url: str, timeout_s: float = 30.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        res = call_health(base_url, timeout_s=2.0)
        if res["status_code"] == 200 and res["body_ok"]:
            return res
        time.sleep(0.2)
    raise RuntimeError(f"Server did not become healthy at {base_url}")


def post_detect(
    base_url: str,
    category: str,
    rel_img: str,
    raw_bytes: bytes,
    barrier: threading.Barrier | None = None,
    release_event: threading.Event | None = None,
) -> dict:
    with httpx.Client(timeout=HTTP_TIMEOUT_S) as client:
        if barrier is not None:
            idx = barrier.wait(timeout=30.0)
            if idx == 0 and release_event is not None:
                release_event.set()
        t0 = time.perf_counter()
        try:
            resp = client.post(
                f"{base_url}/api/detect",
                data={
                    "category": category,
                    "mode": PROTOCOL,
                    "use_threshold": "true",
                    "threshold_mode": "reference",
                },
                files={"image": (Path(rel_img).name, raw_bytes, "image/png")},
            )
            t1 = time.perf_counter()
            rec = None
            err = None
            if resp.status_code == 200:
                rec = resp.json()
            else:
                err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            return {
                "status_code": resp.status_code,
                "ok": resp.status_code == 200 and rec is not None,
                "error": err,
                "t_start": t0,
                "t_end": t1,
                "http_e2e_ms": (t1 - t0) * 1000.0,
                "rec": rec,
            }
        except Exception as exc:
            t1 = time.perf_counter()
            return {
                "status_code": None,
                "ok": False,
                "error": repr(exc),
                "t_start": t0,
                "t_end": t1,
                "http_e2e_ms": (t1 - t0) * 1000.0,
                "rec": None,
            }


def load_dev182_index() -> dict[tuple[str, str], dict]:
    dev_data = json.loads((REPO_ROOT / "splits" / "dev_182.json").read_text(encoding="utf-8"))
    idx: dict[tuple[str, str], dict] = {}
    for row in dev_data["rows"]:
        idx[(row["category"], row["image"])] = row
    return idx


def load_exp10_dev182_scores() -> dict[tuple[str, str], float]:
    scores: dict[tuple[str, str], float] = {}
    csv_path = REPO_ROOT / "experiments" / "exp10_m0prime_e1e2" / "dev182_per_image_scores.csv"
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            scores[(row["category"], row["image_id"])] = float(row["fw_agg2_k256_score"])
    return scores


def inspect_server_log(log_path: Path) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    error_keywords = ("ERROR", "CRITICAL", "Traceback", "Exception", "WARNING")
    http_error_patterns = ('" 500 ', '" 503 ', '" 422 ', '" 415 ', '" 413 ', '" 404 ')
    flagged: list[str] = []
    for line in lines:
        if any(k in line for k in error_keywords) or any(p in line for p in http_error_patterns):
            flagged.append(line)
    return {
        "log_file": str(log_path.relative_to(REPO_ROOT)),
        "total_lines": len(lines),
        "flagged_error_or_warning_count": len(flagged),
        "flagged_lines": flagged,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    started_iso = now_iso()
    t_wall0 = time.perf_counter()
    telemetry_start = power_guard.capture_telemetry("e9:start")

    dev_idx = load_dev182_index()
    exp10_scores = load_exp10_dev182_scores()
    banks_cfg = json.loads((REPO_ROOT / "results" / "final" / "banks_config.json").read_text(encoding="utf-8"))
    fw_cfg = banks_cfg["four_window"]
    expected_shas = {c: fw_cfg["categories"][c]["bank_npy_sha256"] for c in fw_cfg["categories"]}

    # Verify all selected images belong to dev_182 and pre-read bytes (consistent with E7)
    raw_map: dict[tuple[str, str], bytes] = {}
    meta_map: dict[tuple[str, str], dict] = {}
    for item in TEST_IMAGES:
        key = (item["category"], item["image"])
        if key not in dev_idx:
            raise RuntimeError(f"Image {key} is NOT in splits/dev_182.json!")
        img_path = DATA_ROOT / item["category"] / item["image"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing image file: {img_path}")
        raw_map[key] = img_path.read_bytes()
        meta_map[key] = dev_idx[key]

    port = free_port()
    base_url = f"http://127.0.0.1:{port}"
    tmp_dir = Path(tempfile.mkdtemp(prefix="e9_concurrency_srv_"))
    server_log_path = OUT_DIR / "server.log"

    env = os.environ.copy()
    env["PATCHCORE_DATA_DIR"] = str(tmp_dir)
    env["PATCHCORE_BACKEND"] = EXPECTED_BACKEND
    env["PYTHONPATH"] = f"{APP_SRC}:{APP_ROOT}"
    env["CUDA_VISIBLE_DEVICES"] = ""

    log_fh = server_log_path.open("w", encoding="utf-8")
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
            "info",
        ],
        cwd=str(APP_ROOT),
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
    )

    per_req_rows: list[dict] = []
    per_round_rows: list[dict] = []
    rss_snapshots: dict[str, dict[str, float]] = {}
    health_initial: dict = {}
    health_final: dict = {}
    history_check: dict = {}
    single_baseline: dict[tuple[str, str], dict] = {}
    warmup_count = 0

    try:
        health_initial = wait_server(base_url)
        rss_snapshots["idle"] = read_proc_rss_mib(proc.pid)
        print(
            f"[{started_iso}] Server ready at {base_url} (pid={proc.pid}, health_ms={health_initial['latency_ms']:.2f}, "
            f"rss={rss_snapshots['idle']})",
            flush=True,
        )

        # Phase 1: Single-request HTTP baseline (with 1 warmup per category)
        warmed_cats: set[str] = set()
        for item in TEST_IMAGES:
            cat = item["category"]
            rel_img = item["image"]
            key = (cat, rel_img)
            if cat not in warmed_cats:
                w = post_detect(base_url, cat, rel_img, raw_map[key])
                if not w["ok"]:
                    raise RuntimeError(f"Warmup failed for {key}: {w}")
                warmed_cats.add(cat)
                warmup_count += 1

            res = post_detect(base_url, cat, rel_img, raw_map[key])
            if not res["ok"]:
                raise RuntimeError(f"Single baseline failed for {key}: {res}")
            rec = res["rec"]
            score = float(rec["score"])
            srv_inf_ms = float(rec["inference_seconds"]) * 1000.0
            exp10_ref = exp10_scores.get(key)
            abs_diff_exp10 = abs(score - exp10_ref) if exp10_ref is not None else None
            sha_ok = rec.get("bank_sha256") == expected_shas[cat]

            single_baseline[key] = {
                "score": score,
                "threshold": float(rec["threshold"]),
                "result": rec["result"],
                "http_e2e_ms": res["http_e2e_ms"],
                "server_inference_ms": srv_inf_ms,
                "bank_sha256": rec["bank_sha256"],
                "exp10_ref_score": exp10_ref,
                "abs_diff_vs_exp10": abs_diff_exp10,
            }
            per_req_rows.append(
                {
                    "phase": "single_baseline",
                    "group_id": "single_baseline",
                    "group_kind": "single_serial",
                    "round": 0,
                    "worker_slot": 0,
                    "category": cat,
                    "image": rel_img,
                    "label": int(meta_map[key]["label"]),
                    "defect_type": meta_map[key]["defect_type"],
                    "status_code": res["status_code"],
                    "ok": res["ok"],
                    "error": res["error"] or "",
                    "t_start_rel_ms": 0.0,
                    "t_end_rel_ms": round(res["http_e2e_ms"], 3),
                    "http_e2e_ms": round(res["http_e2e_ms"], 3),
                    "server_inference_ms": round(srv_inf_ms, 3),
                    "http_minus_server_inf_ms": round(res["http_e2e_ms"] - srv_inf_ms, 3),
                    "score": score,
                    "baseline_single_score": score,
                    "abs_diff_vs_single": 0.0,
                    "exp10_ref_score": exp10_ref,
                    "abs_diff_vs_exp10": abs_diff_exp10,
                    "threshold": float(rec["threshold"]),
                    "result": rec["result"],
                    "result_matches_single": True,
                    "protocol": rec.get("protocol"),
                    "backend": rec.get("backend"),
                    "bank_sha256": rec.get("bank_sha256"),
                    "bank_sha256_ok": sha_ok,
                    "record_id": rec.get("id"),
                }
            )
            print(
                f"  [baseline] {cat:10s} {rel_img:32s} status=200 score={score:.6f} "
                f"diff_exp10={abs_diff_exp10:.2e} http={res['http_e2e_ms']:.1f}ms srv_inf={srv_inf_ms:.1f}ms",
                flush=True,
            )

        rss_snapshots["after_baseline"] = read_proc_rss_mib(proc.pid)

        # Phase 2: Concurrency groups (2 concurrent POST /api/detect + health during & after)
        for grp in CONCURRENCY_GROUPS:
            gid = grp["group_id"]
            gkind = grp["kind"]
            warm_cat = grp["warmup_category"]
            # Warm up the group's starting category once so same_category groups are steady-state
            warm_img = next(img for c, img in grp["pair"] if c == warm_cat)
            w = post_detect(base_url, warm_cat, warm_img, raw_map[(warm_cat, warm_img)])
            if not w["ok"]:
                raise RuntimeError(f"Group warmup failed for {gid}: {w}")
            warmup_count += 1

            for rnd in range(1, REPEATS + 1):
                barrier = threading.Barrier(2)
                release_event = threading.Event()
                round_t0_holder: dict[str, float] = {}

                def run_worker(slot: int, pair_key: tuple[str, str]) -> dict:
                    cat_i, img_i = pair_key
                    return post_detect(
                        base_url,
                        cat_i,
                        img_i,
                        raw_map[pair_key],
                        barrier=barrier,
                        release_event=release_event,
                    )

                with ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"e9-{gid}-r{rnd}") as pool:
                    fut0 = pool.submit(run_worker, 0, grp["pair"][0])
                    fut1 = pool.submit(run_worker, 1, grp["pair"][1])

                    if not release_event.wait(timeout=15.0):
                        raise RuntimeError(f"Barrier release timeout in {gid} round {rnd}")
                    round_t0 = time.perf_counter()
                    round_t0_holder["t0"] = round_t0

                    # Wait briefly so request 1 is actively executing and request 2 is queued
                    time.sleep(HEALTH_PROBE_DELAY_S)
                    h_during = call_health(base_url, timeout_s=10.0)

                    res0 = fut0.result(timeout=HTTP_TIMEOUT_S + 10.0)
                    res1 = fut1.result(timeout=HTTP_TIMEOUT_S + 10.0)
                    round_t1 = time.perf_counter()

                # Health check immediately after both concurrent requests finish
                h_after = call_health(base_url, timeout_s=10.0)

                # Reference epoch: earliest request start in this round
                ref_t0 = min(res0["t_start"], res1["t_start"])
                round_wall_ms = (max(res0["t_end"], res1["t_end"]) - ref_t0) * 1000.0

                h_dur_start_rel = (h_during["t_start"] - ref_t0) * 1000.0
                h_dur_end_rel = (h_during["t_end"] - ref_t0) * 1000.0
                r0_start_rel = (res0["t_start"] - ref_t0) * 1000.0
                r0_end_rel = (res0["t_end"] - ref_t0) * 1000.0
                r1_start_rel = (res1["t_start"] - ref_t0) * 1000.0
                r1_end_rel = (res1["t_end"] - ref_t0) * 1000.0

                both_in_flight = (
                    (r0_start_rel <= h_dur_start_rel < r0_end_rel)
                    and (r1_start_rel <= h_dur_start_rel < r1_end_rel)
                )
                finished_before_both_done = (h_dur_end_rel < r0_end_rel) and (h_dur_end_rel < r1_end_rel)

                round_diffs: list[float] = []
                parsed_pair = []
                for slot, (pair_key, res) in enumerate(zip(grp["pair"], (res0, res1))):
                    cat_i, img_i = pair_key
                    base = single_baseline[pair_key]
                    rec = res["rec"]
                    score = float(rec["score"]) if rec else None
                    srv_inf_ms = float(rec["inference_seconds"]) * 1000.0 if rec else None
                    diff_single = abs(score - base["score"]) if score is not None else None
                    exp10_ref = exp10_scores.get(pair_key)
                    diff_exp10 = abs(score - exp10_ref) if (score is not None and exp10_ref is not None) else None
                    if diff_single is not None:
                        round_diffs.append(diff_single)
                    t_s_rel = (res["t_start"] - ref_t0) * 1000.0
                    t_e_rel = (res["t_end"] - ref_t0) * 1000.0
                    row_dict = {
                        "phase": "concurrent_2x",
                        "group_id": gid,
                        "group_kind": gkind,
                        "round": rnd,
                        "worker_slot": slot,
                        "category": cat_i,
                        "image": img_i,
                        "label": int(meta_map[pair_key]["label"]),
                        "defect_type": meta_map[pair_key]["defect_type"],
                        "status_code": res["status_code"],
                        "ok": res["ok"],
                        "error": res["error"] or "",
                        "t_start_rel_ms": round(t_s_rel, 3),
                        "t_end_rel_ms": round(t_e_rel, 3),
                        "http_e2e_ms": round(res["http_e2e_ms"], 3),
                        "server_inference_ms": round(srv_inf_ms, 3) if srv_inf_ms is not None else None,
                        "http_minus_server_inf_ms": (
                            round(res["http_e2e_ms"] - srv_inf_ms, 3) if srv_inf_ms is not None else None
                        ),
                        "score": score,
                        "baseline_single_score": base["score"],
                        "abs_diff_vs_single": diff_single,
                        "exp10_ref_score": exp10_ref,
                        "abs_diff_vs_exp10": diff_exp10,
                        "threshold": float(rec["threshold"]) if rec and rec.get("threshold") is not None else None,
                        "result": rec.get("result") if rec else None,
                        "result_matches_single": (rec.get("result") == base["result"]) if rec else False,
                        "protocol": rec.get("protocol") if rec else None,
                        "backend": rec.get("backend") if rec else None,
                        "bank_sha256": rec.get("bank_sha256") if rec else None,
                        "bank_sha256_ok": (rec.get("bank_sha256") == expected_shas[cat_i]) if rec else False,
                        "record_id": rec.get("id") if rec else None,
                    }
                    per_req_rows.append(row_dict)
                    parsed_pair.append(row_dict)

                r0, r1 = parsed_pair[0], parsed_pair[1]
                round_max_diff = max(round_diffs) if len(round_diffs) == 2 else None
                per_round_rows.append(
                    {
                        "group_id": gid,
                        "group_kind": gkind,
                        "round": rnd,
                        "req0_cat": r0["category"],
                        "req0_image": r0["image"],
                        "req0_status": r0["status_code"],
                        "req0_http_ms": r0["http_e2e_ms"],
                        "req0_srv_inf_ms": r0["server_inference_ms"],
                        "req0_score": r0["score"],
                        "req0_abs_diff_single": r0["abs_diff_vs_single"],
                        "req1_cat": r1["category"],
                        "req1_image": r1["image"],
                        "req1_status": r1["status_code"],
                        "req1_http_ms": r1["http_e2e_ms"],
                        "req1_srv_inf_ms": r1["server_inference_ms"],
                        "req1_score": r1["score"],
                        "req1_abs_diff_single": r1["abs_diff_vs_single"],
                        "round_wall_ms": round(round_wall_ms, 3),
                        "round_max_abs_diff_single": round_max_diff,
                        "health_during_start_rel_ms": round(h_dur_start_rel, 3),
                        "health_during_end_rel_ms": round(h_dur_end_rel, 3),
                        "health_during_status": h_during["status_code"],
                        "health_during_ms": round(h_during["latency_ms"], 3),
                        "health_during_body_ok": h_during["body_ok"],
                        "both_reqs_in_flight_at_health_start": both_in_flight,
                        "health_during_finished_before_both_done": finished_before_both_done,
                        "health_after_status": h_after["status_code"],
                        "health_after_ms": round(h_after["latency_ms"], 3),
                        "health_after_body_ok": h_after["body_ok"],
                    }
                )
                print(
                    f"  [2x {gid:20s} r{rnd}] "
                    f"req0={r0['status_code']} ({r0['http_e2e_ms']:.1f}ms, inf={r0['server_inference_ms']:.1f}ms) | "
                    f"req1={r1['status_code']} ({r1['http_e2e_ms']:.1f}ms, inf={r1['server_inference_ms']:.1f}ms) | "
                    f"wall={round_wall_ms:.1f}ms | max_diff={round_max_diff} | "
                    f"h_dur={h_during['status_code']}/{h_during['latency_ms']:.2f}ms(in_flight={both_in_flight}) | "
                    f"h_aft={h_after['status_code']}/{h_after['latency_ms']:.2f}ms",
                    flush=True,
                )

        health_final = call_health(base_url, timeout_s=10.0)
        rss_snapshots["after_concurrency"] = read_proc_rss_mib(proc.pid)

        # Verify persisted history count matches warmup + baseline + concurrent calls
        expected_total_detections = warmup_count + len(TEST_IMAGES) + len(CONCURRENCY_GROUPS) * REPEATS * 2
        with httpx.Client(timeout=10.0) as client:
            hresp = client.get(f"{base_url}/api/history", params={"limit": 100})
            hitems = hresp.json().get("items", []) if hresp.status_code == 200 else []
            history_check = {
                "status_code": hresp.status_code,
                "expected_detections": expected_total_detections,
                "actual_history_count": len(hitems),
                "count_matches": (hresp.status_code == 200 and len(hitems) == expected_total_detections),
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
        log_fh.close()
        safe_cleanup_tempdir(tmp_dir)

    telemetry_end = power_guard.capture_telemetry("e9:end")
    log_audit = inspect_server_log(server_log_path)

    # Write CSV outputs
    per_req_csv = OUT_DIR / "per_request_records.csv"
    with per_req_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PER_REQ_FIELDS)
        w.writeheader()
        w.writerows(per_req_rows)

    per_round_csv = OUT_DIR / "per_round_health.csv"
    with per_round_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PER_ROUND_FIELDS)
        w.writeheader()
        w.writerows(per_round_rows)

    # Aggregate statistics
    conc_rows = [r for r in per_req_rows if r["phase"] == "concurrent_2x"]
    base_rows = [r for r in per_req_rows if r["phase"] == "single_baseline"]

    def _stats(vals: list[float]) -> dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "n": int(arr.size),
            "mean": round(float(arr.mean()), 3),
            "std": round(float(arr.std(ddof=1)), 3) if arr.size > 1 else 0.0,
            "min": round(float(arr.min()), 3),
            "median": round(float(np.median(arr)), 3),
            "max": round(float(arr.max()), 3),
        }

    group_summaries = {}
    for grp in CONCURRENCY_GROUPS:
        gid = grp["group_id"]
        g_reqs = [r for r in conc_rows if r["group_id"] == gid]
        g_rnds = [r for r in per_round_rows if r["group_id"] == gid]
        first_fin = [min(r["req0_http_ms"], r["req1_http_ms"]) for r in g_rnds]
        second_fin = [max(r["req0_http_ms"], r["req1_http_ms"]) for r in g_rnds]
        group_summaries[gid] = {
            "kind": grp["kind"],
            "rounds": len(g_rnds),
            "total_requests": len(g_reqs),
            "all_http_200": all(r["status_code"] == 200 and r["ok"] for r in g_reqs),
            "max_abs_diff_vs_single": float(max(r["abs_diff_vs_single"] for r in g_reqs)),
            "max_abs_diff_vs_exp10": float(max(r["abs_diff_vs_exp10"] for r in g_reqs)),
            "all_results_match_single": all(r["result_matches_single"] for r in g_reqs),
            "all_bank_sha256_ok": all(r["bank_sha256_ok"] for r in g_reqs),
            "first_finisher_http_ms": _stats(first_fin),
            "second_finisher_http_ms": _stats(second_fin),
            "all_requests_http_ms": _stats([r["http_e2e_ms"] for r in g_reqs]),
            "server_inference_ms": _stats([r["server_inference_ms"] for r in g_reqs]),
            "round_wall_ms": _stats([r["round_wall_ms"] for r in g_rnds]),
            "health_during_ms": _stats([r["health_during_ms"] for r in g_rnds]),
            "health_after_ms": _stats([r["health_after_ms"] for r in g_rnds]),
            "all_health_during_200_ok": all(
                r["health_during_status"] == 200 and r["health_during_body_ok"] for r in g_rnds
            ),
            "all_health_after_200_ok": all(
                r["health_after_status"] == 200 and r["health_after_body_ok"] for r in g_rnds
            ),
            "all_health_during_verified_in_flight": all(
                r["both_reqs_in_flight_at_health_start"] and r["health_during_finished_before_both_done"]
                for r in g_rnds
            ),
        }

    overall = {
        "concurrency_level": 2,
        "protocol": PROTOCOL,
        "bank_id": fw_cfg["bank_id"],
        "backend": EXPECTED_BACKEND,
        "categories_covered": sorted({r["category"] for r in conc_rows}),
        "total_groups": len(CONCURRENCY_GROUPS),
        "rounds_per_group": REPEATS,
        "total_rounds": len(per_round_rows),
        "total_concurrent_requests": len(conc_rows),
        "all_concurrent_http_200": all(r["status_code"] == 200 and r["ok"] for r in conc_rows),
        "timeouts_or_errors": sum(1 for r in conc_rows if not r["ok"]),
        "max_abs_diff_vs_single_http": float(max(r["abs_diff_vs_single"] for r in conc_rows)),
        "max_abs_diff_vs_exp10_csv": float(max(r["abs_diff_vs_exp10"] for r in conc_rows)),
        "baseline_max_abs_diff_vs_exp10_csv": float(max(r["abs_diff_vs_exp10"] for r in base_rows)),
        "all_results_match_single": all(r["result_matches_single"] for r in conc_rows),
        "all_bank_sha256_ok": all(r["bank_sha256_ok"] for r in conc_rows),
        "all_health_during_200_ok": all(
            r["health_during_status"] == 200 and r["health_during_body_ok"] for r in per_round_rows
        ),
        "all_health_after_200_ok": all(
            r["health_after_status"] == 200 and r["health_after_body_ok"] for r in per_round_rows
        ),
        "all_health_during_verified_in_flight": all(
            r["both_reqs_in_flight_at_health_start"] and r["health_during_finished_before_both_done"]
            for r in per_round_rows
        ),
        "single_baseline_http_ms": _stats([r["http_e2e_ms"] for r in base_rows]),
        "single_baseline_server_inf_ms": _stats([r["server_inference_ms"] for r in base_rows]),
        "concurrent_all_http_ms": _stats([r["http_e2e_ms"] for r in conc_rows]),
        "concurrent_first_finisher_http_ms": _stats(
            [min(r["req0_http_ms"], r["req1_http_ms"]) for r in per_round_rows]
        ),
        "concurrent_second_finisher_http_ms": _stats(
            [max(r["req0_http_ms"], r["req1_http_ms"]) for r in per_round_rows]
        ),
        "concurrent_server_inf_ms": _stats([r["server_inference_ms"] for r in conc_rows]),
        "health_during_ms": _stats([r["health_during_ms"] for r in per_round_rows]),
        "health_after_ms": _stats([r["health_after_ms"] for r in per_round_rows]),
        "server_log_clean": log_audit["flagged_error_or_warning_count"] == 0,
        "history_persisted_match": history_check["count_matches"],
    }

    finished_iso = now_iso()
    summary = {
        "schema": "exp14-e9-concurrency-summary-v1",
        "started_at": started_iso,
        "finished_at": finished_iso,
        "wall_seconds": round(time.perf_counter() - t_wall0, 3),
        "dataset": "splits/dev_182.json (dev only; holdout_421 not touched)",
        "server_config": {
            "app_target": "system.app:app",
            "host": "127.0.0.1",
            "port": port,
            "backend": EXPECTED_BACKEND,
            "protocol": PROTOCOL,
            "bank_id": fw_cfg["bank_id"],
            "expected_bank_sha256": {c: expected_shas[c] for c in ("grid", "metal_nut", "screw")},
            "concurrency_architecture": "FastAPI async /api/detect dispatches run_detection to ThreadPoolExecutor(max_workers=1); sync /api/health runs on AnyIO default threadpool; SQLite WAL + busy_timeout=5000ms",
        },
        "health_initial": {
            "status_code": health_initial["status_code"],
            "latency_ms": round(health_initial["latency_ms"], 3),
            "body": health_initial["body"],
            "body_ok": health_initial["body_ok"],
        },
        "health_final": {
            "status_code": health_final["status_code"],
            "latency_ms": round(health_final["latency_ms"], 3),
            "body": health_final["body"],
            "body_ok": health_final["body_ok"],
        },
        "single_baseline": {f"{k[0]}/{k[1]}": v for k, v in single_baseline.items()},
        "group_summaries": group_summaries,
        "overall": overall,
        "history_check": history_check,
        "server_rss_snapshots_mib": rss_snapshots,
        "server_log_audit": log_audit,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "output_files": {
            "per_request_csv": str(per_req_csv.relative_to(REPO_ROOT)),
            "per_round_health_csv": str(per_round_csv.relative_to(REPO_ROOT)),
            "server_log": str(server_log_path.relative_to(REPO_ROOT)),
        },
    }

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{finished_iso}] E9 DONE in {summary['wall_seconds']}s | "
        f"all_200={overall['all_concurrent_http_200']} | max_diff_single={overall['max_abs_diff_vs_single_http']} | "
        f"max_diff_exp10={overall['max_abs_diff_vs_exp10_csv']} | "
        f"h_dur_ok={overall['all_health_during_200_ok']}(in_flight={overall['all_health_during_verified_in_flight']}) | "
        f"h_aft_ok={overall['all_health_after_200_ok']} | log_clean={overall['server_log_clean']} | "
        f"hist_ok={overall['history_persisted_match']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
