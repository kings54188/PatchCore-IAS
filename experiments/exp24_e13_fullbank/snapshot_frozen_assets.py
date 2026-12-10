#!/usr/bin/env python3
"""Snapshot and verify SHA-256 of 47 frozen assets + 7 app guards + 5 datasets + 3 splits for E13."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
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
SPLIT_FILES = (
    "splits/dev_182.json",
    "splits/holdout_421.json",
    "splits/train_val_only_manifest.csv",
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


def collect_env_info() -> dict:
    import faiss
    import numpy
    import onnxruntime
    import PIL
    import scipy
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
                mem_gib = round(int(line.split()[1]) / (1024 * 1024), 3)
                break
    except OSError:
        pass

    git_head = None
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), text=True).strip()
    except Exception:
        pass

    return {
        "hostname": platform.node(),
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
        "pillow_version": PIL.__version__,
        "git_head": git_head,
    }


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

    split_files: dict[str, str] = {}
    for rel in SPLIT_FILES:
        p = REPO_ROOT / rel
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"Missing or symlink split file: {p}")
        split_files[rel] = sha256_file(p)

    holdout_log = REPO_ROOT / "results" / "final" / "holdout_access_log.jsonl"
    log_bytes = holdout_log.read_bytes()

    return {
        "schema": "exp21-e13-frozen-assets-snapshot-v1",
        "recorded_at": now_iso(),
        "ac_online": read_ac_status(),
        "env": collect_env_info(),
        "total_frozen_files": len(flat),
        "total_app_guard_files": len(app_guards),
        "total_split_files": len(split_files),
        "total_datasets": len(EXISTING_5_CATEGORIES),
        "group_counts": {k: len(v) for k, v in groups.items()},
        "groups": groups,
        "files": flat,
        "app_guard_files": app_guards,
        "split_files": split_files,
        "existing_5_datasets": snapshot_existing_5_datasets(),
        "holdout_access_log_sha256": hashlib.sha256(log_bytes).hexdigest(),
        "holdout_access_log_lines": len(log_bytes.decode("utf-8").splitlines()),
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
            f"[{now_iso()}] BEFORE snapshot saved: {snap['total_frozen_files']}/47 frozen + "
            f"{snap['total_app_guard_files']}/7 app guard + {snap['total_datasets']}/5 datasets + "
            f"{snap['total_split_files']}/3 splits, holdout_log={snap['holdout_access_log_lines']} lines"
        )
        return 0

    if not before_path.is_file():
        raise FileNotFoundError(f"Baseline snapshot missing: {before_path}")
    before = json.loads(before_path.read_text(encoding="utf-8"))

    changed_frozen = [
        k for k in sorted(set(before["files"]) | set(snap["files"]))
        if before["files"].get(k) != snap["files"].get(k)
    ]
    changed_guard = [
        k for k in sorted(set(before["app_guard_files"]) | set(snap["app_guard_files"]))
        if before["app_guard_files"].get(k) != snap["app_guard_files"].get(k)
    ]
    changed_splits = [
        k for k in sorted(set(before["split_files"]) | set(snap["split_files"]))
        if before["split_files"].get(k) != snap["split_files"].get(k)
    ]
    changed_datasets = [
        c for c in EXISTING_5_CATEGORIES
        if before["existing_5_datasets"].get(c) != snap["existing_5_datasets"].get(c)
    ]
    holdout_log_unchanged = (
        before["holdout_access_log_sha256"] == snap["holdout_access_log_sha256"]
        and before["holdout_access_log_lines"] == snap["holdout_access_log_lines"]
    )
    all_match = (
        len(changed_frozen) == 0
        and len(snap["files"]) == len(before["files"]) == 47
        and len(changed_guard) == 0
        and len(snap["app_guard_files"]) == 7
        and len(changed_splits) == 0
        and len(snap["split_files"]) == 3
        and len(changed_datasets) == 0
        and holdout_log_unchanged
    )

    snap["all_match_before"] = all_match
    snap["changed_files"] = changed_frozen
    snap["changed_app_guard_files"] = changed_guard
    snap["changed_split_files"] = changed_splits
    snap["changed_datasets"] = changed_datasets
    snap["holdout_log_unchanged"] = holdout_log_unchanged

    after_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not all_match:
        raise RuntimeError(
            f"CRITICAL: Frozen/guard/split/dataset modified! frozen={changed_frozen}, "
            f"guard={changed_guard}, splits={changed_splits}, datasets={changed_datasets}, "
            f"holdout_log_unchanged={holdout_log_unchanged}"
        )

    print(
        f"[{now_iso()}] VERIFY PASS: 47/47 frozen + 7/7 app guard + 5/5 datasets + 3/3 splits "
        f"match BEFORE snapshot byte-for-byte; holdout_access_log unchanged ({snap['holdout_access_log_lines']} lines)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
