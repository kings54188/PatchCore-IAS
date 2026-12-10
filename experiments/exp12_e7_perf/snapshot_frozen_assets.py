#!/usr/bin/env python3
"""Snapshot and verify SHA-256 of all 47 frozen assets (+ app readonly guard) for E7.

Frozen asset set (47 files total):
- app/system/reference_thresholds.json (1)
- results/final/banks_config.json (1)
- app/artifacts/m0prime-centre/** (15 files: 5 cats x 3 files)
- app/artifacts/bc4-fourwindow/** (15 files: 5 cats x 3 files)
- Archived M0:
    app/artifacts/m0-metal-nut-20261109-1045/** (3 files)
    app/artifacts/stage-d-20261109/** (12 files)

Additional read-only guard files (not modifying app code or tests):
- app/src/adrepro/system_inference.py
- app/system/app.py
- app/tests/test_v2_closed_loop.py
- app/system/models/wide_resnet50_2_legacy_bn_l2l3.onnx
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    REPO_ROOT / "app" / "src" / "adrepro" / "system_inference.py",
    REPO_ROOT / "app" / "system" / "app.py",
    REPO_ROOT / "app" / "tests" / "test_v2_closed_loop.py",
    REPO_ROOT / "app" / "system" / "models" / "wide_resnet50_2_legacy_bn_l2l3.onnx",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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

    app_guard: dict[str, str] = {}
    for p in APP_GUARD_FILES:
        if p.is_symlink() or not p.is_file():
            raise FileNotFoundError(f"Missing or symlink app guard file: {p}")
        app_guard[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)

    return {
        "schema": "exp12-e7-frozen-assets-snapshot-v1",
        "recorded_at": now_iso(),
        "total_files": len(flat),
        "group_counts": {k: len(v) for k, v in groups.items()},
        "groups": groups,
        "files": flat,
        "app_guard_files": app_guard,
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
        before_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
        ref_sha = snap["files"]["app/system/reference_thresholds.json"]
        cfg_sha = snap["files"]["results/final/banks_config.json"]
        print(
            f"[{now_iso()}] Recorded BEFORE snapshot: {snap['total_files']} frozen files + "
            f"{len(snap['app_guard_files'])} app guard files "
            f"(ref_thresholds={ref_sha[:16]}..., banks_config={cfg_sha[:16]}...) -> "
            f"{before_path.relative_to(REPO_ROOT)}"
        )
        return 0

    if not before_path.is_file():
        raise FileNotFoundError(f"Baseline snapshot missing: {before_path}")
    before = json.loads(before_path.read_text(encoding="utf-8"))
    b_files = before["files"]
    a_files = snap["files"]
    b_guard = before.get("app_guard_files", {})
    a_guard = snap.get("app_guard_files", {})

    changed = [k for k in sorted(set(b_files) | set(a_files)) if b_files.get(k) != a_files.get(k)]
    changed_guard = [k for k in sorted(set(b_guard) | set(a_guard)) if b_guard.get(k) != a_guard.get(k)]
    all_match = len(changed) == 0 and len(a_files) == len(b_files) == 47 and len(changed_guard) == 0
    snap["all_match_before"] = all_match
    snap["changed_files"] = changed
    snap["changed_app_guard_files"] = changed_guard
    after_path.write_text(json.dumps(snap, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")

    if not all_match:
        raise RuntimeError(f"CRITICAL: Frozen/app assets modified! changed={changed}, guard={changed_guard}")

    print(
        f"[{now_iso()}] VERIFY PASS: all {snap['total_files']}/47 frozen files + "
        f"{len(a_guard)}/4 app guard files match BEFORE snapshot byte-for-byte -> "
        f"{after_path.relative_to(REPO_ROOT)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
