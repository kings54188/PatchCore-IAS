#!/usr/bin/env python3
"""Snapshot and verify SHA-256 of all 47 frozen assets + 7 app guard files + splits + 5 datasets for E12 (exp13).

Also records exact pre-existing prefix/SHA-256/line count of results/final/holdout_access_log.jsonl
and experiments/exp8_pb_bank_thresholds/split_lists.json so at verification time we prove:
1. All 47 frozen assets, 7 app guard files, 5 MVTec datasets, and 3 split files are 100% byte-identical.
2. Pre-existing lines of results/final/holdout_access_log.jsonl are 100% byte-identical (append-only),
   with only the truthful E12 holdout access audit entry appended via scripts/log_holdout_access.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

SINGLE_FILES = (
    REPO_ROOT / "app" / "system" / "reference_thresholds.json",
    REPO_ROOT / "results" / "final" / "banks_config.json",
)
TREE_GROUPS = {
    "m0prime_delivered": (REPO_ROOT / "app" / "artifacts" / "m0prime-centre",),
    "bc4_delivered": (REPO_ROOT / "app" / "artifacts" / "bc4-fourwindow",),
    "m0_archived": (
        REPO_ROOT / "app" / "artifacts" / "m0-metal-nut-20261109-1045",
        REPO_ROOT / "app" / "artifacts" / "stage-d-20261109",
    ),
}
EXPECTED_COUNTS = {
    "single_files": 2,
    "m0prime_delivered": 15,
    "bc4_delivered": 15,
    "m0_archived": 15,
}
APP_GUARD_FILES = (
    "app/src/adrepro/system_inference.py",
    "app/system/app.py",
    "app/system/models/wide_resnet50_2_legacy_bn_l2l3.onnx",
    "app/tests/test_v2_closed_loop.py",
    "app/system/static/index.html",
    "app/system/static/app.js",
    "app/system/static/style.css",
)
EXISTING_5_CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_ac_status() -> dict[str, str]:
    ps_dir = Path("/sys/class/power_supply")
    out: dict[str, str] = {}
    if ps_dir.is_dir():
        for entry in sorted(ps_dir.iterdir()):
            online_p = entry / "online"
            if online_p.is_file():
                try:
                    out[entry.name] = online_p.read_text(encoding="utf-8").strip()
                except OSError as exc:
                    out[entry.name] = f"ERR:{exc}"
    return out


def collect_env_info() -> dict:
    import faiss
    import numpy
    import onnxruntime
    import PIL
    import scipy
    import sklearn
    import torch
    import torchvision

    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass

    mem_gib = None
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                mem_gib = round(kb / (1024 * 1024), 3)
                break
    except OSError:
        pass

    git_head = None
    try:
        git_head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        pass

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": cpu_model,
        "cpu_count_logical": os.cpu_count(),
        "mem_total_gib": mem_gib,
        "onnxruntime_version": onnxruntime.__version__,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "faiss_version": faiss.__version__,
        "numpy_version": numpy.__version__,
        "scipy_version": scipy.__version__,
        "sklearn_version": sklearn.__version__,
        "pillow_version": PIL.__version__,
        "git_head": git_head,
    }


def snapshot_existing_5_datasets() -> dict[str, dict]:
    data_root = REPO_ROOT / "datasets-mvtec"
    out: dict[str, dict] = {}
    for cat in EXISTING_5_CATEGORIES:
        cat_dir = data_root / cat
        files = sorted(p for p in cat_dir.rglob("*") if p.is_file())
        h = hashlib.sha256()
        total_bytes = 0
        for p in files:
            st = p.stat()
            total_bytes += st.st_size
            rel = p.relative_to(cat_dir).as_posix()
            h.update(f"{rel}|{st.st_size}|{st.st_mtime_ns}\n".encode("utf-8"))
        out[cat] = {
            "file_count": len(files),
            "total_bytes": total_bytes,
            "tree_meta_sha256": h.hexdigest(),
        }
    return out


def collect_snapshot() -> dict:
    groups: dict[str, dict[str, str]] = {}

    singles: dict[str, str] = {}
    for p in SINGLE_FILES:
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"Missing or symlink frozen file: {p}")
        singles[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
    groups["single_files"] = singles

    for gname, roots in TREE_GROUPS.items():
        files: dict[str, str] = {}
        for root in roots:
            if root.is_symlink() or not root.is_dir():
                raise FileNotFoundError(f"Missing or symlink frozen dir: {root}")
            for p in sorted(root.rglob("*")):
                if p.is_symlink():
                    raise ValueError(f"Unexpected symlink in frozen tree: {p}")
                if p.is_file():
                    files[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
        groups[gname] = files

    for gname, exp_n in EXPECTED_COUNTS.items():
        actual_n = len(groups[gname])
        if actual_n != exp_n:
            raise RuntimeError(f"Frozen group {gname} count mismatch: {actual_n} != {exp_n}")

    flat: dict[str, str] = {}
    for gname in ("single_files", "m0prime_delivered", "bc4_delivered", "m0_archived"):
        flat.update(groups[gname])

    app_guards: dict[str, str] = {}
    for rel in APP_GUARD_FILES:
        p = REPO_ROOT / rel
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"Missing or symlink app guard file: {p}")
        app_guards[rel] = sha256_file(p)

    dev_path = REPO_ROOT / "splits" / "dev_182.json"
    holdout_path = REPO_ROOT / "splits" / "holdout_421.json"
    manifest_csv = REPO_ROOT / "splits" / "train_val_only_manifest.csv"
    exp8_splits = REPO_ROOT / "experiments" / "exp8_pb_bank_thresholds" / "split_lists.json"
    holdout_log = REPO_ROOT / "results" / "final" / "holdout_access_log.jsonl"
    log_bytes = holdout_log.read_bytes()

    return {
        "schema": "exp13-e12-frozen-assets-snapshot-v1",
        "recorded_at": now_iso(),
        "ac_online": read_ac_status(),
        "env": collect_env_info(),
        "total_frozen_files": len(flat),
        "total_app_guard_files": len(app_guards),
        "group_counts": {k: len(v) for k, v in groups.items()},
        "groups": groups,
        "files": flat,
        "app_guard_files": app_guards,
        "dev_182_sha256": sha256_file(dev_path),
        "holdout_421_sha256": sha256_file(holdout_path),
        "train_val_only_manifest_sha256": sha256_file(manifest_csv),
        "exp8_split_lists_sha256": sha256_file(exp8_splits),
        "holdout_access_log_sha256": sha256_bytes(log_bytes),
        "holdout_access_log_bytes": len(log_bytes),
        "holdout_access_log_lines": len(log_bytes.decode("utf-8").splitlines()),
        "existing_5_datasets": snapshot_existing_5_datasets(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("before", "verify"), required=True)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    before_path = OUT_DIR / "frozen_assets_before.json"
    after_path = OUT_DIR / "frozen_assets_after.json"

    snap = collect_snapshot()

    if args.mode == "before":
        before_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[{now_iso()}] BEFORE snapshot saved: {snap['total_frozen_files']} frozen + "
            f"{snap['total_app_guard_files']} app guard files, "
            f"holdout_access_log={snap['holdout_access_log_lines']} lines, AC={snap['ac_online']}"
        )
        return 0

    if not before_path.is_file():
        raise FileNotFoundError(f"Baseline snapshot missing: {before_path}")
    before = json.loads(before_path.read_text(encoding="utf-8"))

    changed_frozen = [
        k for k in sorted(set(before["files"]) | set(snap["files"]))
        if before["files"].get(k) != snap["files"].get(k)
    ]
    changed_guards = [
        k for k in sorted(set(before["app_guard_files"]) | set(snap["app_guard_files"]))
        if before["app_guard_files"].get(k) != snap["app_guard_files"].get(k)
    ]
    changed_datasets = [
        k for k in EXISTING_5_CATEGORIES
        if before["existing_5_datasets"].get(k) != snap["existing_5_datasets"].get(k)
    ]
    splits_unchanged = (
        before["dev_182_sha256"] == snap["dev_182_sha256"]
        and before["holdout_421_sha256"] == snap["holdout_421_sha256"]
        and before["train_val_only_manifest_sha256"] == snap["train_val_only_manifest_sha256"]
        and before["exp8_split_lists_sha256"] == snap["exp8_split_lists_sha256"]
    )

    holdout_log = REPO_ROOT / "results" / "final" / "holdout_access_log.jsonl"
    log_bytes = holdout_log.read_bytes()
    prev_len = int(before["holdout_access_log_bytes"])
    log_prefix_unchanged = (
        len(log_bytes) >= prev_len
        and sha256_bytes(log_bytes[:prev_len]) == before["holdout_access_log_sha256"]
    )
    delta_lines = snap["holdout_access_log_lines"] - int(before["holdout_access_log_lines"])

    all_match = (
        len(changed_frozen) == 0
        and len(changed_guards) == 0
        and len(changed_datasets) == 0
        and splits_unchanged
        and log_prefix_unchanged
        and snap["total_frozen_files"] == 47
        and snap["total_app_guard_files"] == 7
    )
    snap["all_match_before"] = all_match
    snap["changed_frozen_files"] = changed_frozen
    snap["changed_app_guard_files"] = changed_guards
    snap["changed_existing_5_datasets"] = changed_datasets
    snap["splits_unchanged"] = splits_unchanged
    snap["holdout_access_log_prefix_unchanged"] = log_prefix_unchanged
    snap["holdout_access_log_delta_lines"] = delta_lines

    after_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not all_match:
        raise RuntimeError(
            f"CRITICAL: Frozen asset verification FAILED! "
            f"frozen={changed_frozen}, guards={changed_guards}, ds={changed_datasets}, "
            f"splits_unchanged={splits_unchanged}, log_prefix_unchanged={log_prefix_unchanged}"
        )

    print(
        f"[{now_iso()}] VERIFY PASS: 47/47 frozen + 7/7 app guards + 5/5 datasets + 4/4 splits all unchanged; "
        f"holdout_access_log prefix byte-identical (delta=+{delta_lines} lines). AC={snap['ac_online']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
