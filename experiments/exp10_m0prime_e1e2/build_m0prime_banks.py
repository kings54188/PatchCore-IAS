#!/usr/bin/env python3
"""E1 Step 1: Build five-class M0' center224 PatchCore banks on the exact exp8 80% train/good split.

Reuses Phase 1 / P-B primitives verbatim:
- Frozen Legacy-BN ONNX backbone (wide_resnet50_2_legacy_bn_l2l3.onnx, CPU FP32, 4 threads)
- Center-crop D1 transform (adrepro.domains.d1_image: resize shorter side 256 bilinear + center crop 224)
- PrecomputedNormApproximateGreedyCoresetSampler (seed=0, use_backbone_rng_offset=True)
- Exact M0 target vector capacities (17248 / 25088 / 17561 / 16699 / 20697; total 97,293)
- Exact exp8 seed=42 80/20 split (experiments/exp8_pb_bank_thresholds/split_lists.json)

Note on coreset_ratio:
- Center224 extracts 1 crop per image (784 patches/image) vs Bc(4)'s 4 tiles/image (3,136 patches/image).
- Under equal-capacity P-B rule (80% train/good -> 100% M0 capacity), exact coreset_ratio is
  (target_vectors + 0.5) / (n_build * 784) ~= 0.10 / 0.8 = 0.125 (vs Bc(4)' 0.025 / 0.8 = 0.03125).

Exports atomically into:
  app/artifacts/m0prime-centre/<cat>/bank/{bank.npy, bank.json}
  app/artifacts/m0prime-centre/<cat>/run_identity.json

Strictly read-only with respect to all 15 frozen M0 files and all 15 live Bc(4)' files.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
EXP6_DIR = REPO_ROOT / "experiments" / "exp6_bc4_build_wire"
EXP8_DIR = REPO_ROOT / "experiments" / "exp8_pb_bank_thresholds"

for _p in (APP_SRC, EXP6_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adrepro.domains import d1_image  # noqa: E402
from adrepro.m0_bank import load_bank, save_bank  # noqa: E402
from adrepro.system_inference import CATEGORIES, ONNX_MODEL_PATH, _get_ort_session  # noqa: E402
from build_bc4_banks import (  # noqa: E402
    BN_MODE,
    DATA_ROOT,
    MANIFEST_CSV,
    MANIFEST_SHA,
    NUM_STARTING_POINTS,
    PROJECTION_DIM,
    SEED,
    TARGET_BANK_SIZE,
    UPSTREAM_COMMIT,
    USE_BACKBONE_RNG_OFFSET,
    VENDOR_MANIFEST,
    VENDOR_ROOT,
    WEIGHTS_PATH,
    WEIGHT_SHA,
    compute_exact_percentage,
    load_train_rows,
    pil_to_tensor,
    sample_bc4_coreset,
    sha256_file,
    verify_vendor_tree,
    write_run_identity_atomic,
)
from patchcore.common import Aggregator, Preprocessing  # noqa: E402
from patchcore.patchcore import PatchMaker  # noqa: E402
from patchcore.sampler import ApproximateGreedyCoresetSampler  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
SPLIT_LISTS_PATH = EXP8_DIR / "split_lists.json"
EXPECTED_SPLIT_LISTS_SHA = "d452b55ce410583faef35a7a6ba4e393778f59c329c25a7878329f0ed858eab3"
SUMMARY_OUT = OUT_DIR / "build_summary.json"

ARTIFACTS_ROOT = APP_ROOT / "artifacts"
FINAL_M0PRIME_DIR = ARTIFACTS_ROOT / "m0prime-centre"
STAGING_M0PRIME_DIR = ARTIFACTS_ROOT / ".m0prime-centre-e1-staging"
BC4_LIVE_DIR = ARTIFACTS_ROOT / "bc4-fourwindow"
M0_DIRS = (
    ARTIFACTS_ROOT / "m0-metal-nut-20261109-1045",
    ARTIFACTS_ROOT / "stage-d-20261109",
)

M0PRIME_BANK_TYPE = "m0prime_center224"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def snapshot_tree_shas(roots: tuple[Path, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.is_symlink():
                raise ValueError(f"Unexpected symlink in frozen tree: {p}")
            if p.is_file():
                out[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
    return out


def verify_split_integrity_and_bc4_parity(split_payload: dict, split_lists_sha: str) -> dict:
    """Verify 80/20 disjointness, completeness vs manifest, and exact parity with live Bc(4)'."""
    if split_lists_sha != EXPECTED_SPLIT_LISTS_SHA:
        raise RuntimeError(f"split_lists.json SHA mismatch: {split_lists_sha} != {EXPECTED_SPLIT_LISTS_SHA}")
    if int(split_payload["seed"]) != 42:
        raise RuntimeError(f"Expected split seed=42, got {split_payload['seed']}")

    checks: dict[str, dict] = {}
    for cat in CATEGORIES:
        cat_split = split_payload["categories"][cat]
        build_rel = list(cat_split["build_relpaths"])
        calib_rel = list(cat_split["calibration_relpaths"])
        build_set = set(build_rel)
        calib_set = set(calib_rel)

        # 1) Disjointness & no duplicates
        if len(build_rel) != len(build_set) or len(calib_rel) != len(calib_set):
            raise RuntimeError(f"Duplicate entries in split_lists for {cat}")
        overlap = build_set & calib_set
        if overlap:
            raise RuntimeError(f"Non-empty overlap between build and calib for {cat}: {sorted(overlap)[:5]}")

        # 2) Completeness vs train_val_only_manifest.csv
        manifest_rows = load_train_rows(cat)
        manifest_set = {r["image"] for r in manifest_rows}
        if (build_set | calib_set) != manifest_set:
            raise RuntimeError(f"Union of build+calib != manifest train/good for {cat}")
        if len(build_rel) != int(cat_split["build_count"]) or len(calib_rel) != int(cat_split["calibration_count"]):
            raise RuntimeError(f"Split count mismatch for {cat}")

        # 3) Exact parity with live Bc(4)' run_identity.json
        bc4_id = json.loads((BC4_LIVE_DIR / cat / "run_identity.json").read_text(encoding="utf-8"))
        if bc4_id.get("split_lists_sha256") != split_lists_sha:
            raise RuntimeError(f"Bc(4)' split_lists_sha256 mismatch for {cat}")
        if int(bc4_id.get("train_split_seed", -1)) != 42:
            raise RuntimeError(f"Bc(4)' train_split_seed mismatch for {cat}")
        if int(bc4_id.get("train_images_count", -1)) != len(build_rel):
            raise RuntimeError(f"Bc(4)' train_images_count mismatch for {cat}")

        checks[cat] = {
            "total_train_good": len(manifest_set),
            "build_count": len(build_rel),
            "calibration_count": len(calib_rel),
            "overlap_count": 0,
            "union_matches_manifest": True,
            "matches_bc4_prime_split_sha256": True,
            "matches_bc4_prime_build_count": True,
        }
    return checks


def extract_center224_pool_onnx(
    train_rows: list[dict],
    data_root: Path,
    category: str,
    *,
    verify_image_sha: bool = True,
) -> tuple[np.ndarray, float]:
    """Extract center224 (D1) candidate pool using frozen Legacy-BN ONNX backbone (CPU FP32)."""
    sess = _get_ort_session()
    patch_maker = PatchMaker(3, stride=1)
    preprocessing = Preprocessing([512, 1024], 1024).eval()
    aggregator = Aggregator(target_dim=1024).eval()

    n_imgs = len(train_rows)
    expected_n = n_imgs * 784
    pool = np.empty((expected_n, 1024), dtype=np.float32)

    t0 = time.perf_counter()
    offset = 0
    with torch.no_grad():
        for idx, row in enumerate(train_rows, start=1):
            img_path = data_root / category / row["image"]
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing training image: {img_path}")
            if verify_image_sha and row.get("image_sha256") and sha256_file(img_path) != row["image_sha256"]:
                raise ValueError(f"Training image SHA-256 mismatch: {img_path}")

            with Image.open(img_path) as im:
                crop_224 = d1_image(im, resize=256, crop=224)

            ten = pil_to_tensor(crop_224)
            l2_np, l3_np = sess.run(["layer2", "layer3"], {"input": ten.numpy()})
            feats = [torch.from_numpy(l2_np), torch.from_numpy(l3_np)]
            patched = [patch_maker.patchify(x, return_spatial_info=True) for x in feats]
            patch_shapes = [x[1] for x in patched]
            features = [x[0] for x in patched]
            ref_num_patches = patch_shapes[0]
            for i in range(1, len(features)):
                _f = features[i]
                pd = patch_shapes[i]
                _f = _f.reshape(_f.shape[0], pd[0], pd[1], *_f.shape[2:])
                _f = _f.permute(0, -3, -2, -1, 1, 2)
                perm_base = _f.shape
                _f = _f.reshape(-1, *_f.shape[-2:])
                _f = F.interpolate(
                    _f.unsqueeze(1),
                    size=(ref_num_patches[0], ref_num_patches[1]),
                    mode="bilinear",
                    align_corners=False,
                )
                _f = _f.squeeze(1).reshape(*perm_base[:-2], ref_num_patches[0], ref_num_patches[1])
                _f = _f.permute(0, -2, -1, 1, 2, 3)
                _f = _f.reshape(len(_f), -1, *_f.shape[-3:])
                features[i] = _f
            features = [x.reshape(-1, *x.shape[-3:]) for x in features]
            features = preprocessing(features)
            features = aggregator(features)
            feat_np = features.detach().cpu().numpy()
            if feat_np.shape != (784, 1024):
                raise ValueError(f"Unexpected center224 feature shape: {feat_np.shape}")
            pool[offset : offset + 784] = feat_np
            offset += 784

            if idx % 50 == 0 or idx == n_imgs:
                elapsed = time.perf_counter() - t0
                print(
                    f"    [{now_iso()}] extract {idx}/{n_imgs} images "
                    f"({elapsed:.1f}s, {elapsed / idx:.3f} s/img)",
                    flush=True,
                )

    if offset != expected_n or not np.isfinite(pool).all():
        raise ValueError(f"Invalid candidate pool for {category}: offset={offset}, expected={expected_n}")
    return pool, float(time.perf_counter() - t0)


def build_m0prime_identity(
    category: str,
    coreset_ratio: float,
    target_vectors: int,
    onnx_sha256: str,
    *,
    train_images_count: int,
    split_seed: int,
    split_lists_sha256: str,
) -> dict:
    return {
        "bank_type": M0PRIME_BANK_TYPE,
        "bn_mode": BN_MODE,
        "category": category,
        "config": {
            "augmentation": False,
            "backbone": "wide_resnet50_2",
            "bn_mode": BN_MODE,
            "coreset_ratio": float(coreset_ratio),
            "crop": 224,
            "embedding_dimension": 1024,
            "extraction_backend": "onnx_cpu_fp32",
            "k": 1,
            "layers": ["layer2", "layer3"],
            "number_of_starting_points": NUM_STARTING_POINTS,
            "patchsize": 3,
            "projection_dim": PROJECTION_DIM,
            "resize": 256,
            "sampler": "approx_greedy_coreset",
            "seed": SEED,
            "target_vectors": int(target_vectors),
            "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
            "weights": "IMAGENET1K_V1",
        },
        "coreset_ratio": float(coreset_ratio),
        "manifest_sha256": MANIFEST_SHA,
        "onnx_model_sha256": onnx_sha256,
        "patchcore_commit": UPSTREAM_COMMIT,
        "seed": SEED,
        "split_lists_sha256": split_lists_sha256,
        "target_vectors": int(target_vectors),
        "train_images_count": int(train_images_count),
        "train_split_fraction": 0.8,
        "train_split_policy": "holdout_80_20_seed42",
        "train_split_seed": int(split_seed),
        "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
        "weights_sha256": WEIGHT_SHA,
    }


def safe_rmtree_staging_dir(target: Path) -> None:
    s = str(target).strip()
    if not s:
        raise ValueError("Refusing to delete empty path")
    resolved = target.resolve()
    home = Path.home().resolve()
    if resolved in (Path("/"), home) or home.is_relative_to(resolved):
        raise ValueError(f"Refusing unsafe delete path: {resolved}")
    if resolved.parent != ARTIFACTS_ROOT.resolve() or not resolved.name.startswith(".m0prime-centre-e1-"):
        raise ValueError(f"Refusing delete outside staging marker: {resolved}")
    if not (REPO_ROOT / ".git").exists():
        raise ValueError("Repo safety marker .git missing")
    if resolved.exists():
        shutil.rmtree(resolved)


def run_smoke() -> int:
    print(f"[{now_iso()}] === M0' BUILDER SMOKE TEST ===", flush=True)
    if sha256_file(MANIFEST_CSV) != MANIFEST_SHA:
        raise ValueError("Manifest SHA-256 mismatch")
    if sha256_file(WEIGHTS_PATH) != WEIGHT_SHA:
        raise ValueError("Weights SHA-256 mismatch")
    verify_vendor_tree(VENDOR_ROOT, VENDOR_MANIFEST)
    onnx_sha = sha256_file(ONNX_MODEL_PATH)
    split_payload = json.loads(SPLIT_LISTS_PATH.read_text(encoding="utf-8"))
    split_sha = sha256_file(SPLIT_LISTS_PATH)
    checks = verify_split_integrity_and_bc4_parity(split_payload, split_sha)
    print(f"[{now_iso()}] Split integrity & Bc(4)' parity PASS across {len(checks)} categories (onnx={onnx_sha[:12]}...)", flush=True)

    rows = load_train_rows("metal_nut")[:2]
    pool, ext_s = extract_center224_pool_onnx(rows, DATA_ROOT, "metal_nut", verify_image_sha=True)
    pct = compute_exact_percentage(len(pool), 196)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    _tmp = torchvision.models.wide_resnet50_2(weights=None)
    del _tmp
    with torch.no_grad():
        ref_bank = np.ascontiguousarray(
            ApproximateGreedyCoresetSampler(pct, torch.device("cpu")).run(pool),
            dtype=np.float32,
        )

    fast_bank, cs_s = sample_bc4_coreset(pool, pct, 196, log_interval=0)
    if not np.array_equal(ref_bank, fast_bank):
        raise AssertionError("Fast precomputed-norm coreset sampler diverged from upstream on center224!")
    print(
        f"[{now_iso()}] SMOKE PASS: pool={pool.shape}, bank={fast_bank.shape}, "
        f"bit_equal_vs_upstream=True, extract={ext_s:.2f}s, coreset={cs_s:.3f}s",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Run 2-image smoke test + split verification")
    parser.add_argument("--resume", action="store_true", help="Resume from verified categories in staging dir")
    args = parser.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if args.smoke:
        return run_smoke()

    started_iso = now_iso()
    t_all = time.perf_counter()

    # Pre-flight integrity checks
    if sha256_file(MANIFEST_CSV) != MANIFEST_SHA:
        raise ValueError("Manifest SHA-256 mismatch")
    if sha256_file(WEIGHTS_PATH) != WEIGHT_SHA:
        raise ValueError("Weights SHA-256 mismatch")
    verify_vendor_tree(VENDOR_ROOT, VENDOR_MANIFEST)
    onnx_sha = sha256_file(ONNX_MODEL_PATH)

    split_payload = json.loads(SPLIT_LISTS_PATH.read_text(encoding="utf-8"))
    split_lists_sha = sha256_file(SPLIT_LISTS_PATH)
    split_seed = int(split_payload["seed"])
    split_checks = verify_split_integrity_and_bc4_parity(split_payload, split_lists_sha)

    m0_before = snapshot_tree_shas(M0_DIRS)
    bc4_before = snapshot_tree_shas((BC4_LIVE_DIR,))

    if FINAL_M0PRIME_DIR.exists():
        raise FileExistsError(f"Destination already exists; refusing to overwrite: {FINAL_M0PRIME_DIR}")

    if not args.resume and STAGING_M0PRIME_DIR.exists():
        safe_rmtree_staging_dir(STAGING_M0PRIME_DIR)
    STAGING_M0PRIME_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"[{started_iso}] Starting E1 M0' (80%-subset center224) CPU FP32 bank build\n"
        f"  staging={STAGING_M0PRIME_DIR.relative_to(REPO_ROOT)}\n"
        f"  final={FINAL_M0PRIME_DIR.relative_to(REPO_ROOT)}\n"
        f"  onnx_model={ONNX_MODEL_PATH.name} ({onnx_sha[:12]}...)\n"
        f"  split_seed={split_seed}, split_lists_sha256={split_lists_sha[:16]}..., coreset_seed={SEED}, threads=4",
        flush=True,
    )

    per_cat_results: dict[str, dict] = {}

    for cat in CATEGORIES:
        cat_t0 = time.perf_counter()
        cat_split = split_payload["categories"][cat]
        allowed_relpaths = set(cat_split["build_relpaths"])
        all_train_rows = load_train_rows(cat)
        build_rows = [r for r in all_train_rows if r["image"] in allowed_relpaths]
        build_rows.sort(key=lambda r: r["image"])

        if len(build_rows) != int(cat_split["build_count"]):
            raise RuntimeError(f"Row count mismatch for {cat}: {len(build_rows)} != {cat_split['build_count']}")
        if [r["image"] for r in build_rows] != cat_split["build_relpaths"]:
            raise RuntimeError(f"Build image list mismatch for {cat}")

        n_train = len(build_rows)
        n_cand = n_train * 784
        target_vecs = int(TARGET_BANK_SIZE[cat])
        pct = compute_exact_percentage(n_cand, target_vecs)

        identity = build_m0prime_identity(
            cat,
            pct,
            target_vecs,
            onnx_sha,
            train_images_count=n_train,
            split_seed=split_seed,
            split_lists_sha256=split_lists_sha,
        )

        cat_dir = STAGING_M0PRIME_DIR / cat
        bank_dir = cat_dir / "bank"
        id_path = cat_dir / "run_identity.json"

        if args.resume and bank_dir.is_dir() and id_path.is_file():
            existing_id = json.loads(id_path.read_text(encoding="utf-8"))
            if existing_id == identity:
                loaded_bank, loaded_meta = load_bank(bank_dir, identity)
                if loaded_bank.shape == (target_vecs, 1024):
                    print(
                        f"[{now_iso()}] [{cat}] RESUME skip (verified): "
                        f"vectors={target_vecs}, sha256={loaded_meta['bank_file_sha256']}",
                        flush=True,
                    )
                    per_cat_results[cat] = {
                        "resumed": True,
                        "total_train_images": int(cat_split["total_train_good"]),
                        "build_train_images": n_train,
                        "calibration_images": int(cat_split["calibration_count"]),
                        "candidate_patches": n_cand,
                        "coreset_ratio": pct,
                        "bank_vectors": target_vecs,
                        "bank_bytes": int((bank_dir / "bank.npy").stat().st_size),
                        "bank_file_sha256": loaded_meta["bank_file_sha256"],
                        "bank_raw_sha256": loaded_meta["bank_raw_sha256"],
                        "extract_seconds": loaded_meta["statistics"].get("extract_seconds"),
                        "coreset_seconds": loaded_meta["statistics"].get("coreset_seconds"),
                        "build_seconds": loaded_meta["statistics"].get("build_seconds"),
                    }
                    del loaded_bank
                    gc.collect()
                    continue

        print(
            f"\n[{now_iso()}] [{cat}] Building M0' (80% center224) bank: "
            f"train={n_train}/{cat_split['total_train_good']}, candidates={n_cand:,}, "
            f"target={target_vecs:,}, pct={pct:.8f}",
            flush=True,
        )

        pool, ext_s = extract_center224_pool_onnx(build_rows, DATA_ROOT, cat, verify_image_sha=True)
        print(
            f"[{now_iso()}] [{cat}] Extraction done in {ext_s:.2f}s "
            f"({ext_s / n_train:.3f} s/img); starting Coreset sampling...",
            flush=True,
        )

        bank, cs_s = sample_bc4_coreset(pool, pct, target_vecs, log_interval=5000)
        del pool
        gc.collect()

        build_s = float(time.perf_counter() - cat_t0)
        stats = {
            "build_seconds": build_s,
            "candidate_patches": int(n_cand),
            "coreset_ratio": float(pct),
            "coreset_seconds": float(cs_s),
            "coreset_vectors": int(target_vecs),
            "dimension": 1024,
            "extract_seconds": float(ext_s),
            "per_tile_patch_grid": [28, 28],
            "tiles_per_image": 1,
            "train_images": int(n_train),
            "train_split_policy": "holdout_80_20_seed42",
        }

        meta = save_bank(bank_dir, bank, identity, stats)
        write_run_identity_atomic(id_path, identity)

        ver_bank, ver_meta = load_bank(bank_dir, json.loads(id_path.read_text(encoding="utf-8")))
        if ver_bank.shape != (target_vecs, 1024) or ver_meta["bank_file_sha256"] != meta["bank_file_sha256"]:
            raise RuntimeError(f"Staging round-trip load_bank verification failed for {cat}")
        del bank, ver_bank
        gc.collect()

        rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        per_cat_results[cat] = {
            "resumed": False,
            "total_train_images": int(cat_split["total_train_good"]),
            "build_train_images": n_train,
            "calibration_images": int(cat_split["calibration_count"]),
            "candidate_patches": n_cand,
            "coreset_ratio": pct,
            "bank_vectors": target_vecs,
            "bank_bytes": int((bank_dir / "bank.npy").stat().st_size),
            "bank_file_sha256": meta["bank_file_sha256"],
            "bank_raw_sha256": meta["bank_raw_sha256"],
            "extract_seconds": float(ext_s),
            "coreset_seconds": float(cs_s),
            "build_seconds": build_s,
            "process_max_rss_mib": float(rss_mib),
        }
        print(
            f"[{now_iso()}] [{cat}] STAGED & VERIFIED in {build_s:.2f}s "
            f"(ext={ext_s:.1f}s, coreset={cs_s:.1f}s, max_rss={rss_mib:.0f} MiB) | "
            f"sha256={meta['bank_file_sha256']}",
            flush=True,
        )

    # Atomic move staging -> app/artifacts/m0prime-centre
    print(f"\n[{now_iso()}] Atomically publishing staging into {FINAL_M0PRIME_DIR.relative_to(REPO_ROOT)}...", flush=True)
    os.rename(STAGING_M0PRIME_DIR, FINAL_M0PRIME_DIR)

    # Final load_bank round-trip verification at live destination
    for cat in CATEGORIES:
        cat_dir = FINAL_M0PRIME_DIR / cat
        id_loaded = json.loads((cat_dir / "run_identity.json").read_text(encoding="utf-8"))
        ver_bank, ver_meta = load_bank(cat_dir / "bank", id_loaded)
        expected_sha = per_cat_results[cat]["bank_file_sha256"]
        expected_vecs = int(TARGET_BANK_SIZE[cat])
        if ver_bank.shape != (expected_vecs, 1024) or ver_meta["bank_file_sha256"] != expected_sha:
            raise RuntimeError(f"Live destination load_bank verification failed for {cat}")
        del ver_bank
        gc.collect()
    print(f"[{now_iso()}] All 5 M0' banks verified via load_bank() at {FINAL_M0PRIME_DIR.relative_to(REPO_ROOT)}!", flush=True)

    # Verify all 15 M0 files and all 15 Bc(4)' files untouched
    m0_after = snapshot_tree_shas(M0_DIRS)
    bc4_after = snapshot_tree_shas((BC4_LIVE_DIR,))
    if m0_after != m0_before:
        raise RuntimeError("CRITICAL: M0 artifacts changed during M0' build!")
    if bc4_after != bc4_before:
        raise RuntimeError("CRITICAL: Bc(4)' artifacts changed during M0' build!")

    total_s = float(time.perf_counter() - t_all)
    finished_iso = now_iso()
    summary = {
        "schema": "exp10-e1-m0prime-build-summary-v1",
        "started_at": started_iso,
        "finished_at": finished_iso,
        "total_seconds": total_s,
        "bank_id": "M0'",
        "bank_type": M0PRIME_BANK_TYPE,
        "bn_mode": BN_MODE,
        "coreset_seed": SEED,
        "split_seed": split_seed,
        "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
        "coreset_ratio_note": (
            "center224 extracts 1 crop (784 patches) per image vs Bc(4)' 4 tiles (3136 patches); "
            "keeping capacity equal to M0 on 80% train/good yields coreset_ratio ~= 0.10/0.8 = 0.125 "
            "(vs Bc(4)' 0.025/0.8 = 0.03125)."
        ),
        "weights_sha256": WEIGHT_SHA,
        "manifest_sha256": MANIFEST_SHA,
        "onnx_model_sha256": onnx_sha,
        "patchcore_commit": UPSTREAM_COMMIT,
        "split_lists_path": SPLIT_LISTS_PATH.relative_to(REPO_ROOT).as_posix(),
        "split_lists_sha256": split_lists_sha,
        "split_integrity_checks": split_checks,
        "out_root": FINAL_M0PRIME_DIR.relative_to(REPO_ROOT).as_posix(),
        "total_build_images": sum(v["build_train_images"] for v in per_cat_results.values()),
        "total_calibration_images": sum(v["calibration_images"] for v in per_cat_results.values()),
        "total_candidate_patches": sum(v["candidate_patches"] for v in per_cat_results.values()),
        "total_bank_vectors": sum(v["bank_vectors"] for v in per_cat_results.values()),
        "m0_assets_unchanged": True,
        "m0_file_count_verified": len(m0_after),
        "bc4_assets_unchanged": True,
        "bc4_file_count_verified": len(bc4_after),
        "process_max_rss_mib": float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0),
        "categories": per_cat_results,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n[{finished_iso}] === ALL 5 M0' BANKS BUILT & VERIFIED in {total_s:.2f}s "
        f"(total_vectors={summary['total_bank_vectors']:,}, m0_unchanged=True, bc4_unchanged=True) ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
