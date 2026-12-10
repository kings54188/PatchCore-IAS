#!/usr/bin/env python3
"""E12 Step 1: Generate and verify 5-tier nested train/good splits (20%, 40%, 60%, 80%, 100%) with seed=42.

Rules:
- Per category (metal_nut, screw, cable, transistor, grid), take sorted filenames of train/good
  verified against splits/train_val_only_manifest.csv and datasets-mvtec/<cat>/train/good/*.png.
- Shuffle with random.Random(42).shuffle(list(sorted_filenames)).
- Take first int(n * frac) images for frac in (0.2, 0.4, 0.6, 0.8), and all n images for 1.0.
- Verify strict nesting (tier_20 ⊂ tier_40 ⊂ tier_60 ⊂ tier_80 ⊂ tier_100).
- Verify tier_80 matches experiments/exp8_pb_bank_thresholds/split_lists.json item-for-item.
- Verify zero overlap with dev_182.json and holdout_421.json.
- Save canonical file lists and SHA-256 digests to experiments/exp13_scaling_curve/split_lists_nested.json.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_SRC = REPO_ROOT / "app" / "src"
if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from adrepro.system_inference import CATEGORIES  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = REPO_ROOT / "datasets-mvtec"
MANIFEST_CSV = REPO_ROOT / "splits" / "train_val_only_manifest.csv"
DEV_SPLIT_JSON = REPO_ROOT / "splits" / "dev_182.json"
HOLDOUT_SPLIT_JSON = REPO_ROOT / "splits" / "holdout_421.json"
EXP8_SPLIT_JSON = REPO_ROOT / "experiments" / "exp8_pb_bank_thresholds" / "split_lists.json"
SPLIT_OUT = OUT_DIR / "split_lists_nested.json"

SPLIT_SEED = 42
TIERS = (
    ("tier_20", 20, 0.2),
    ("tier_40", 40, 0.4),
    ("tier_60", 60, 0.6),
    ("tier_80", 80, 0.8),
    ("tier_100", 100, 1.0),
)
EXPECTED_EXP8_SHA = "d452b55ce410583faef35a7a6ba4e393778f59c329c25a7878329f0ed858eab3"
EXPECTED_MANIFEST_SHA = "9872f05c1080da92fa8247bbe42de4ccb7fc701d510a42fecce49d6f8bd2f954"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_lines(items: list[str]) -> str:
    return hashlib.sha256(("\n".join(items) + "\n").encode("utf-8")).hexdigest()


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_sha = sha256_file(MANIFEST_CSV)
    if manifest_sha != EXPECTED_MANIFEST_SHA:
        raise RuntimeError(f"Manifest SHA mismatch: {manifest_sha} != {EXPECTED_MANIFEST_SHA}")
    exp8_sha = sha256_file(EXP8_SPLIT_JSON)
    if exp8_sha != EXPECTED_EXP8_SHA:
        raise RuntimeError(f"exp8 split_lists.json SHA mismatch: {exp8_sha} != {EXPECTED_EXP8_SHA}")

    with MANIFEST_CSV.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))

    exp8_payload = json.loads(EXP8_SPLIT_JSON.read_text(encoding="utf-8"))
    dev_imgs = {(r["category"], r["image"]) for r in json.loads(DEV_SPLIT_JSON.read_text(encoding="utf-8"))["rows"]}
    holdout_imgs = {
        (r["category"], r["image"]) for r in json.loads(HOLDOUT_SPLIT_JSON.read_text(encoding="utf-8"))["rows"]
    }

    categories_out: dict[str, dict] = {}
    tier_totals = {tid: 0 for tid, _, _ in TIERS}

    for cat in CATEGORIES:
        m_rows = [r for r in manifest_rows if r["category"] == cat and r["split"] == "train"]
        m_rows.sort(key=lambda r: r["image"])
        m_relpaths = [r["image"] for r in m_rows]
        m_sha_map = {r["image"]: r["image_sha256"] for r in m_rows}

        disk_dir = DATA_ROOT / cat / "train" / "good"
        d_relpaths = sorted(f"train/good/{p.name}" for p in disk_dir.glob("*.png"))
        if m_relpaths != d_relpaths:
            raise RuntimeError(f"Manifest vs disk mismatch for {cat}: {len(m_relpaths)} vs {len(d_relpaths)}")

        for rel in m_relpaths:
            if (cat, rel) in dev_imgs or (cat, rel) in holdout_imgs:
                raise RuntimeError(f"Leakage detected for {cat}/{rel}")

        filenames = [Path(rel).name for rel in m_relpaths]
        shuffled = list(filenames)
        rng = random.Random(SPLIT_SEED)
        rng.shuffle(shuffled)

        n_total = len(shuffled)
        tiers_out: dict[str, dict] = {}
        prev_prefix: list[str] = []
        prev_set: set[str] = set()

        for tid, pct_int, frac in TIERS:
            n_build = n_total if frac >= 1.0 else int(n_total * frac)
            shuffled_prefix = shuffled[:n_build]
            build_files = sorted(shuffled_prefix)
            build_relpaths = [f"train/good/{fn}" for fn in build_files]
            build_set = set(build_files)

            assert len(build_set) == n_build
            assert shuffled_prefix[: len(prev_prefix)] == prev_prefix, f"Prefix nesting failed for {cat}/{tid}"
            assert prev_set.issubset(build_set), f"Set nesting failed for {cat}/{tid}"

            if tid == "tier_80":
                exp8_cat = exp8_payload["categories"][cat]
                if build_files != exp8_cat["build_files"]:
                    raise RuntimeError(f"tier_80 build_files mismatch vs exp8 for {cat}")
                if build_relpaths != exp8_cat["build_relpaths"]:
                    raise RuntimeError(f"tier_80 build_relpaths mismatch vs exp8 for {cat}")
                if shuffled_prefix != exp8_cat["shuffled_order_build_files"]:
                    raise RuntimeError(f"tier_80 shuffled prefix mismatch vs exp8 for {cat}")

            # Record sorted relpath list SHA-256 and manifest image SHA-256 digest
            file_list_sha256 = sha256_lines(build_relpaths)
            image_content_manifest_sha256 = sha256_lines(
                [f"{rel}|{m_sha_map[rel]}" for rel in build_relpaths]
            )
            tiers_out[tid] = {
                "tier_pct": pct_int,
                "target_fraction": frac,
                "build_count": n_build,
                "actual_fraction": n_build / n_total,
                "file_list_sha256": file_list_sha256,
                "image_content_manifest_sha256": image_content_manifest_sha256,
                "build_files": build_files,
                "build_relpaths": build_relpaths,
                "shuffled_order_build_files": shuffled_prefix,
            }
            tier_totals[tid] += n_build
            prev_prefix = shuffled_prefix
            prev_set = build_set

        categories_out[cat] = {
            "total_train_good": n_total,
            "matches_exp8_tier80": True,
            "strict_nested_1_to_5": True,
            "tiers": tiers_out,
        }
        counts_str = " / ".join(f"{pct}%={tiers_out[tid]['build_count']}" for tid, pct, _ in TIERS)
        print(f"  [{cat:10s}] total={n_total:3d} | {counts_str} | exp8_tier80=MATCH", flush=True)

    assert tier_totals["tier_80"] == 992, f"Expected 992 at 80%, got {tier_totals['tier_80']}"
    assert tier_totals["tier_100"] == 1241, f"Expected 1241 at 100%, got {tier_totals['tier_100']}"

    payload = {
        "schema": "exp13-e12-nested-train-good-splits-v1",
        "created_at": now_iso(),
        "seed": SPLIT_SEED,
        "rng_method": "python random.Random(42).shuffle(sorted_filenames) independently per category; first int(n * frac) for 20%/40%/60%/80% and all n for 100%; canonical sorted relpaths for deterministic extraction",
        "tiers": [{"tier_id": tid, "tier_pct": pct, "target_fraction": frac} for tid, pct, frac in TIERS],
        "manifest_csv": "splits/train_val_only_manifest.csv",
        "manifest_sha256": manifest_sha,
        "exp8_split_lists_path": "experiments/exp8_pb_bank_thresholds/split_lists.json",
        "exp8_split_lists_sha256": exp8_sha,
        "all_tier80_match_exp8": True,
        "all_strictly_nested": True,
        "tier_totals": tier_totals,
        "categories": categories_out,
    }
    SPLIT_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_sha = sha256_file(SPLIT_OUT)
    print(
        f"[{now_iso()}] Saved {SPLIT_OUT.relative_to(REPO_ROOT)} (sha256={out_sha})\n"
        f"  Totals: {tier_totals}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
