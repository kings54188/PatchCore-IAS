#!/usr/bin/env python3
"""Restore and verify the released thesis CSV table set.

The public release does not include source images and inference identity/model
assets needed to rerun scoring. This tool therefore restores the frozen,
committed CSV snapshots and validates each against the released run manifest;
it never claims to recompute metrics from images.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_tables(out_dir: Path, banks_config: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    source_dir = ROOT / "results/final/tables"
    summary = json.loads((source_dir / "repro_run_summary.json").read_text(encoding="utf-8"))
    config = json.loads(banks_config.read_text(encoding="utf-8"))
    if summary.get("active_pair") != config.get("active_pair"):
        raise ValueError("released table snapshot uses a different active bank pair")
    outputs = []
    for item in summary.get("outputs", []):
        relative = Path(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe path in run summary: {relative}")
        source = ROOT / relative
        target = out_dir / relative.name
        if not source.is_file() or source.is_symlink():
            raise FileNotFoundError(f"released table missing: {relative}")
        actual = sha256(source)
        if actual != item.get("sha256"):
            raise ValueError(f"released table checksum mismatch: {relative}")
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        outputs.append({"path": str(target), "sha256": actual, "rows": item.get("rows"),
                        "matches_released_snapshot": True})
    if not outputs:
        raise ValueError("run summary contains no table outputs")
    result = {"schema": "patchcore-public-table-export-v1",
              "source": "released frozen CSV snapshots; metrics not recomputed",
              "active_pair": config["active_pair"], "count": len(outputs),
              "outputs": outputs}
    (out_dir / "table_export_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks-config", type=Path, default=ROOT / "results/final/banks_config.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/final/tables")
    args = parser.parse_args()
    try:
        config_path = args.banks_config if args.banks_config.is_absolute() else ROOT / args.banks_config
        out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
        export_tables(out_dir, config_path)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"[ERROR] {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
