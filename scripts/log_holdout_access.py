#!/usr/bin/env python3
"""Append a report-only access record before reading holdout labels or results."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def log_access(script: str, purpose: str, log: Path) -> dict:
    if not script.strip() or not purpose.strip():
        raise ValueError("script and purpose must be non-empty")
    commit = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": script, "purpose": purpose, "backfilled": False,
        "report_only": True, "git_commit": commit.stdout.strip() or None,
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--script", required=True)
    parser.add_argument("--purpose", required=True)
    parser.add_argument("--log", type=Path, default=ROOT / "results/final/holdout_access_log.jsonl")
    args = parser.parse_args()
    try:
        record = log_access(args.script, args.purpose, args.log)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"[ERROR] {exc}\n")
    print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
