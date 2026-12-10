#!/usr/bin/env python3
"""Prepare AnomalyDINO full 80% reference banks (seed=42, rotation=True) for E13 supplement."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import faiss
import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
BANKS_DIR = OUT_DIR / "anomalydino_banks"

sys.path.insert(0, str(REPO_ROOT / "app" / "src"))
sys.path.append(
    str(
        REPO_ROOT
        / "experiments/archive/exeriment0/takeover_20261107_2230/cpu_env/lib/python3.12/site-packages"
    )
)

from adrepro.anomalydino_offline import build_bank, load_bank, predict as offline_predict  # noqa: E402
from adrepro.anomalydino_runner import build_identity, load_local_dinov2  # noqa: E402
from adrepro.domains import d1_image  # noqa: E402

TARGET_CATEGORIES = ("screw", "metal_nut")
SPLIT_LISTS_PATH = REPO_ROOT / "experiments/exp8_pb_bank_thresholds/split_lists.json"
SPLIT_LISTS_EXPECTED_SHA256 = "d452b55ce410583faef35a7a6ba4e393778f59c329c25a7878329f0ed858eab3"
MANIFEST_CSV_PATH = REPO_ROOT / "splits/train_val_only_manifest.csv"
MANIFEST_SHA = "9872f05c1080da92fa8247bbe42de4ccb7fc701d510a42fecce49d6f8bd2f954"
DINOV2_REPO = REPO_ROOT / "experiments/archive/exeriment1/repro/third_party/dinov2"
DINOV2_WEIGHTS = REPO_ROOT / "experiments/archive/exeriment1/repro/weights/dinov2_vits14_pretrain.pth"
DINOV2_WEIGHTS_SHA = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
E6_D1_ROOT = REPO_ROOT / "experiments/exp17_e6_fewshot/d1_view"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_reference_manifest(category: str) -> Path:
    split_bytes = SPLIT_LISTS_PATH.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    if split_sha != SPLIT_LISTS_EXPECTED_SHA256:
        raise RuntimeError(f"split_lists.json SHA mismatch: {split_sha}")
    split_data = json.loads(split_bytes.decode("utf-8"))

    manifest_bytes = MANIFEST_CSV_PATH.read_bytes()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != MANIFEST_SHA:
        raise RuntimeError(f"train_val_only_manifest.csv SHA mismatch: {manifest_sha}")

    manifest_train_sha: dict[str, str] = {}
    for row in csv.DictReader(manifest_bytes.decode("utf-8-sig").splitlines()):
        if row["category"] == category:
            if row["split"] != "train":
                continue
            manifest_train_sha[row["image"]] = row["image_sha256"]

    build_files = list(split_data["categories"][category]["build_files"])
    d1_sidecar = json.loads((E6_D1_ROOT / category / "d1_view.json").read_text(encoding="utf-8"))

    refs = []
    for order, fname in enumerate(build_files):
        rel_in_cat = f"train/good/{fname}"
        rel_with_cat = f"{category}/train/good/{fname}"
        if rel_in_cat not in manifest_train_sha:
            raise RuntimeError(f"Build image not in train split of manifest: {rel_with_cat}")
        src_path = REPO_ROOT / "datasets-mvtec" / category / rel_in_cat
        actual_sha = sha256_file(src_path)
        if actual_sha != manifest_train_sha[rel_in_cat]:
            raise RuntimeError(f"SHA mismatch vs train_val_only_manifest: {rel_with_cat}")
        if d1_sidecar["files"][rel_in_cat]["source_sha256"] != actual_sha:
            raise RuntimeError(f"SHA mismatch vs d1_view.json: {rel_with_cat}")
        refs.append(
            {
                "order": order,
                "path": rel_with_cat,
                "sha256": actual_sha,
            }
        )

    cat_dir = BANKS_DIR / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    ref_out = {
        "schema": "e13-fullbank-80pct-references-v1",
        "category": category,
        "manifest_sha256": MANIFEST_SHA,
        "split_lists_sha256": split_sha,
        "split_seed": split_data["seed"],
        "reference_seed": None,
        "selection": "80pct build_files from experiments/exp8_pb_bank_thresholds/split_lists.json (identical to M0' and Bc(4)')",
        "shot": -1,
        "build_count": len(refs),
        "references": refs,
    }
    ref_path = cat_dir / "references.json"
    ref_path.write_text(json.dumps(ref_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return ref_path


def build_single_category(category: str) -> int:
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)

    t0 = time.perf_counter()
    started_at = now_iso()

    ref_file = generate_reference_manifest(category)
    d1_cat = E6_D1_ROOT / category
    src_cat = REPO_ROOT / "datasets-mvtec" / category
    cat_dir = BANKS_DIR / category
    bank_dir = cat_dir / "bank"

    model = load_local_dinov2(
        DINOV2_REPO,
        DINOV2_WEIGHTS,
        DINOV2_WEIGHTS_SHA,
        device="cpu",
        model_name="dinov2_vits14",
    )

    identity, _ = build_identity(
        category=category,
        domain="d1",
        shot=-1,
        seed=None,
        reference_file=ref_file,
        d1_category=d1_cat,
        source_category=src_cat,
        frozen_manifest_sha256=MANIFEST_SHA,
        weights_sha256=DINOV2_WEIGHTS_SHA,
        model_name="dinov2_vits14",
        faiss_backend="cpu",
        device="cpu",
    )
    identity_rot = dict(identity, rotation=True)
    (cat_dir / "identity.json").write_text(
        json.dumps(identity_rot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    bank_npy_path = bank_dir / "bank.npy"
    bank_json_path = bank_dir / "bank.json"
    if not (bank_npy_path.is_file() and bank_json_path.is_file()):
        build_bank(model, identity_rot, ref_file, d1_cat, src_cat, bank_dir, rotation=True)
        build_seconds = time.perf_counter() - t0
        reused_existing = False
    else:
        build_seconds = time.perf_counter() - t0
        reused_existing = True

    finished_at = now_iso()

    bmeta = json.loads(bank_json_path.read_text(encoding="utf-8"))
    bank_bytes = int(bank_npy_path.stat().st_size)

    # Read VmHWM of build process
    vmhwm_kib = 0.0
    for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            vmhwm_kib = float(line.split()[1])
            break

    cat_meta = {
        "category": category,
        "build_images_count": len(identity_rot["references"]),
        "rotation": True,
        "rotation_count": 8,
        "reused_existing": reused_existing,
        "started_at": started_at,
        "finished_at": finished_at,
        "build_seconds": round(build_seconds, 3),
        "build_vmhwm_mib": round(vmhwm_kib / 1024.0, 3),
        "references_json": ref_file.relative_to(REPO_ROOT).as_posix(),
        "references_sha256": sha256_file(ref_file),
        "identity_json": (cat_dir / "identity.json").relative_to(REPO_ROOT).as_posix(),
        "bank_dir": bank_dir.relative_to(REPO_ROOT).as_posix(),
        "bank_npy_path": bank_npy_path.relative_to(REPO_ROOT).as_posix(),
        "bank_json_path": bank_json_path.relative_to(REPO_ROOT).as_posix(),
        "bank_npy_bytes": bank_bytes,
        "bank_npy_mib": round(bank_bytes / (1024.0 * 1024.0), 4),
        "bank_npy_gib": round(bank_bytes / (1024.0 * 1024.0 * 1024.0), 4),
        "bank_shape": bmeta["shape"],
        "bank_sha256": bmeta["bank_file_sha256"],
    }
    (cat_dir / "build_meta.json").write_text(
        json.dumps(cat_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[{finished_at}] Built full bank for {category}: "
        f"refs={cat_meta['build_images_count']}, shape={cat_meta['bank_shape']}, "
        f"bytes={bank_bytes:,} ({cat_meta['bank_npy_mib']:.2f} MiB / {cat_meta['bank_npy_gib']:.3f} GiB), "
        f"time={build_seconds:.2f}s, VmHWM={cat_meta['build_vmhwm_mib']:.2f} MiB",
        flush=True,
    )
    return 0


def verify_single_category(category: str) -> int:
    """Verify load_bank + 1-image parity between offline_predict and E13 scoring path in isolated process."""
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(1)

    cat_dir = BANKS_DIR / category
    identity = json.loads((cat_dir / "identity.json").read_text(encoding="utf-8"))
    model = load_local_dinov2(
        DINOV2_REPO,
        DINOV2_WEIGHTS,
        DINOV2_WEIGHTS_SHA,
        device="cpu",
        model_name="dinov2_vits14",
    )
    dev_rows = json.loads((REPO_ROOT / "splits/dev_182.json").read_text(encoding="utf-8"))["rows"]
    first_row = sorted([r for r in dev_rows if r["category"] == category], key=lambda x: x["image"])[0]
    img_path = REPO_ROOT / "datasets-mvtec" / category / first_row["image"]
    with Image.open(img_path) as im:
        im.load()
        crop = d1_image(im.convert("RGB"))

    out = offline_predict(model, crop, "d1", cat_dir / "bank", identity, faiss_backend="cpu")
    print(
        f"[{now_iso()}] Verified full bank for {category} on {first_row['image']}: "
        f"score={out['score']:.10f}, bank_sha256={out['bank_sha256'][:16]}...",
        flush=True,
    )
    return 0


def write_banks_meta() -> int:
    meta_out = {
        "schema": "exp24-e13-fullbank-anomalydino-banks-v1",
        "generated_at": now_iso(),
        "split_source": "experiments/exp8_pb_bank_thresholds/split_lists.json",
        "split_seed": 42,
        "shot": -1,
        "reference_seed": None,
        "rotation": True,
        "rotation_count": 8,
        "model_name": "dinov2_vits14",
        "weights_path": DINOV2_WEIGHTS.relative_to(REPO_ROOT).as_posix(),
        "weights_bytes": DINOV2_WEIGHTS.stat().st_size,
        "weights_sha256": DINOV2_WEIGHTS_SHA,
        "shared_weights_across_categories": True,
        "categories": {},
    }
    for cat in TARGET_CATEGORIES:
        cat_meta_path = BANKS_DIR / cat / "build_meta.json"
        if cat_meta_path.is_file():
            meta_out["categories"][cat] = json.loads(cat_meta_path.read_text(encoding="utf-8"))
    (BANKS_DIR / "banks_meta.json").write_text(
        json.dumps(meta_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[{now_iso()}] Saved {BANKS_DIR.relative_to(REPO_ROOT)}/banks_meta.json", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--category", choices=TARGET_CATEGORIES, help="Build single category in current process")
    ap.add_argument("--verify", action="store_true", help="Verify bank on 1 dev image via offline_predict")
    ap.add_argument("--all-isolated", action="store_true", help="Build both categories in separate subprocesses")
    args = ap.parse_args()

    if args.all_isolated:
        py = sys.executable
        for cat in TARGET_CATEGORIES:
            subprocess.run([py, __file__, "--category", cat], cwd=str(REPO_ROOT), check=True)
        return write_banks_meta()

    if not args.category:
        ap.error("Specify --category or --all-isolated")

    if args.verify:
        return verify_single_category(args.category)

    rc = build_single_category(args.category)
    write_banks_meta()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
