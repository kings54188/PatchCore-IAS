#!/usr/bin/env python3
"""E12 Step 2: Build 5-tier nested scaling-curve banks (20%/40%/60%/80%/100% x M0'/Bc(4)' x 5 classes = 50 banks).

Exact protocol parity with Phase 1 / Exp8 / Exp10:
- ONNX Legacy-BN feature extraction (wide_resnet50_2_legacy_bn_l2l3.onnx, CPU FP32)
  * Parallelized across 4 workers with intra_op_num_threads=1 (verified bit-equal 0.0 max diff vs 4-thread ORT)
  * Extracts 100% sorted train/good features once per (category, mode) into .feat_cache/ and slices exact sorted
    indices per tier (zero redundant ONNX passes across the 5 nested tiers).
- PrecomputedNormApproximateGreedyCoresetSampler (coreset_seed=0, use_backbone_rng_offset=True, torch 4 threads)
- Coreset ratios read verbatim from delivered banks' run_identity.json (M0' ~= 0.125, Bc(4)' ~= 0.03125, exact 4:1 ratio):
  * Strictly equal vector capacity between M0' and Bc(4)' at every (tier, category)
  * Vector count scales naturally with training image count (NOT fixed to 97,293)
  * At 80% tier, all 10 banks' bank.npy SHA-256 MUST match results/final/banks_config.json AND
    app/system/reference_thresholds.json one-by-one (hard gate!).
- Output strictly inside experiments/exp13_scaling_curve/banks/<tier_id>/<cat>/<mode>/.
  NEVER touches app/artifacts/ or any frozen asset!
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
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
EXP6_DIR = REPO_ROOT / "experiments" / "exp6_bc4_build_wire"
EXP10_DIR = REPO_ROOT / "experiments" / "exp10_m0prime_e1e2"

for _p in (APP_SRC, EXP6_DIR, EXP10_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from adrepro.domains import d1_image  # noqa: E402
from adrepro.m0_bank import load_bank, save_bank  # noqa: E402
from adrepro.system_inference import CATEGORIES, ONNX_MODEL_PATH  # noqa: E402
from build_bc4_banks import (  # noqa: E402
    BC4_BANK_TYPE,
    BN_MODE,
    DATA_ROOT,
    MANIFEST_CSV,
    MANIFEST_SHA,
    NUM_STARTING_POINTS,
    PROJECTION_DIM,
    SEED as CORESET_SEED,
    TILES_C,
    UPSTREAM_COMMIT,
    USE_BACKBONE_RNG_OFFSET,
    VENDOR_MANIFEST,
    VENDOR_ROOT,
    WEIGHTS_PATH,
    WEIGHT_SHA,
    arm_c_tiles,
    load_train_rows,
    pil_to_tensor,
    sample_bc4_coreset,
    sha256_file,
    verify_vendor_tree,
    write_run_identity_atomic,
)
from build_m0prime_banks import M0PRIME_BANK_TYPE  # noqa: E402
from patchcore.common import Aggregator, Preprocessing  # noqa: E402
from patchcore.patchcore import PatchMaker  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
SPLIT_PATH = OUT_DIR / "split_lists_nested.json"
BANKS_ROOT = OUT_DIR / "banks"
CACHE_DIR = OUT_DIR / ".feat_cache"
SUMMARY_PATH = OUT_DIR / "build_summary.json"
BANKS_CONFIG_PATH = REPO_ROOT / "results" / "final" / "banks_config.json"
REF_THRESHOLDS_PATH = APP_ROOT / "system" / "reference_thresholds.json"

TIER_IDS = ("tier_20", "tier_40", "tier_60", "tier_80", "tier_100")
REMAINING_TIERS = ("tier_20", "tier_40", "tier_60", "tier_100")
MODES = ("m0prime", "bc4prime")

# Worker globals for parallel ONNX feature extraction
_W_SESS = None
_W_PATCH_MAKER = None
_W_PREPROC = None
_W_AGG = None


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _init_extract_worker() -> None:
    global _W_SESS, _W_PATCH_MAKER, _W_PREPROC, _W_AGG
    import onnxruntime as ort

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _W_SESS = ort.InferenceSession(str(ONNX_MODEL_PATH), sess_options=so, providers=["CPUExecutionProvider"])
    _W_PATCH_MAKER = PatchMaker(3, stride=1)
    _W_PREPROC = Preprocessing([512, 1024], 1024).eval()
    _W_AGG = Aggregator(target_dim=1024).eval()


def _extract_tile_feat(tile_pil: Image.Image) -> np.ndarray:
    ten = pil_to_tensor(tile_pil)
    l2_np, l3_np = _W_SESS.run(["layer2", "layer3"], {"input": ten.numpy()})
    feats = [torch.from_numpy(l2_np), torch.from_numpy(l3_np)]
    with torch.no_grad():
        patched = [_W_PATCH_MAKER.patchify(x, return_spatial_info=True) for x in feats]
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
        features = _W_PREPROC(features)
        features = _W_AGG(features)
        feat_np = features.detach().cpu().numpy()
    if feat_np.shape != (784, 1024) or not np.isfinite(feat_np).all():
        raise ValueError(f"Unexpected tile feature shape/values: {feat_np.shape}")
    return feat_np


def _extract_one_image_worker(task: tuple[int, str, str, str]) -> tuple[int, np.ndarray]:
    idx, img_path_str, expected_sha, mode = task
    img_path = Path(img_path_str)
    if not img_path.is_file():
        raise FileNotFoundError(f"Missing image: {img_path}")
    if expected_sha and sha256_file(img_path) != expected_sha:
        raise ValueError(f"Image SHA-256 mismatch: {img_path}")

    with Image.open(img_path) as im:
        if mode == "m0prime":
            crop_224 = d1_image(im, resize=256, crop=224)
            return idx, _extract_tile_feat(crop_224)
        tiles = arm_c_tiles(im.convert("RGB"))
        out = np.empty((4 * 784, 1024), dtype=np.float32)
        for ti, tile in enumerate(tiles):
            out[ti * 784 : (ti + 1) * 784] = _extract_tile_feat(tile)
        return idx, out


def load_delivered_ratios() -> dict[str, dict[str, float]]:
    """Read exact per-category coreset_ratio from delivered M0' and Bc(4)' run_identity.json."""
    out: dict[str, dict[str, float]] = {}
    for cat in CATEGORIES:
        id_c = json.loads((APP_ROOT / "artifacts" / "m0prime-centre" / cat / "run_identity.json").read_text("utf-8"))
        id_fw = json.loads((APP_ROOT / "artifacts" / "bc4-fourwindow" / cat / "run_identity.json").read_text("utf-8"))
        rc = float(id_c["coreset_ratio"])
        rfw = float(id_fw["coreset_ratio"])
        if abs(rc / rfw - 4.0) > 1e-12:
            raise RuntimeError(f"Delivered ratio 4:1 check failed for {cat}: {rc} vs {rfw}")
        out[cat] = {"m0prime": rc, "bc4prime": rfw}
    return out


def ensure_full100_feat_cache(
    cat: str,
    mode: str,
    all_train_rows: list[dict],
    workers: int,
) -> tuple[Path, float, bool]:
    """Ensure full 100% sorted feature cache exists at .feat_cache/<mode>_<cat>_full100.npy."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tiles_per_img = 1 if mode == "m0prime" else 4
    n_imgs = len(all_train_rows)
    expected_shape = (n_imgs, tiles_per_img * 784, 1024)
    cache_path = CACHE_DIR / f"{mode}_{cat}_full100.npy"
    meta_path = CACHE_DIR / f"{mode}_{cat}_full100.meta.json"

    if cache_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text("utf-8"))
        if (
            meta.get("category") == cat
            and meta.get("mode") == mode
            and tuple(meta.get("shape", ())) == expected_shape
            and meta.get("manifest_sha256") == MANIFEST_SHA
        ):
            arr = np.load(cache_path, mmap_mode="r")
            if arr.shape == expected_shape and arr.dtype == np.float32:
                del arr
                return cache_path, float(meta.get("extract_seconds", 0.0)), True

    print(
        f"[{now_iso()}] [extract][{mode}][{cat}] Extracting full 100% ({n_imgs} imgs, {tiles_per_img} tiles/img) "
        f"with {workers} workers...",
        flush=True,
    )
    t0 = time.perf_counter()
    tasks = [
        (i, str(DATA_ROOT / cat / row["image"]), row.get("image_sha256", ""), mode)
        for i, row in enumerate(all_train_rows)
    ]

    tmp_path = CACHE_DIR / f"{mode}_{cat}_full100.tmp.npy"
    if tmp_path.exists():
        tmp_path.unlink()
    mm = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float32, shape=expected_shape)

    done = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_extract_worker) as ex:
        for idx, feat_arr in ex.map(_extract_one_image_worker, tasks, chunksize=4):
            mm[idx] = feat_arr
            done += 1
            if done % 60 == 0 or done == n_imgs:
                el = time.perf_counter() - t0
                print(f"    [{now_iso()}] [{mode}][{cat}] extracted {done}/{n_imgs} ({el:.1f}s)", flush=True)

    mm.flush()
    del mm
    os.replace(tmp_path, cache_path)
    ext_s = float(time.perf_counter() - t0)
    meta_path.write_text(
        json.dumps(
            {
                "category": cat,
                "mode": mode,
                "shape": list(expected_shape),
                "dtype": "float32",
                "manifest_sha256": MANIFEST_SHA,
                "extract_seconds": ext_s,
                "created_at": now_iso(),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[{now_iso()}] [extract][{mode}][{cat}] Cached {cache_path.name} in {ext_s:.1f}s", flush=True)
    return cache_path, ext_s, False


def build_e12_identity(
    mode: str,
    tier_id: str,
    tier_pct: int,
    cat: str,
    coreset_ratio: float,
    target_vectors: int,
    onnx_sha256: str,
    *,
    train_images_count: int,
    split_seed: int,
    split_lists_sha256: str,
    tier_file_list_sha256: str,
) -> dict:
    base_cfg = {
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
        "seed": CORESET_SEED,
        "target_vectors": int(target_vectors),
        "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
        "weights": "IMAGENET1K_V1",
    }
    ident = {
        "bank_type": M0PRIME_BANK_TYPE if mode == "m0prime" else BC4_BANK_TYPE,
        "bn_mode": BN_MODE,
        "category": cat,
        "config": base_cfg,
        "coreset_ratio": float(coreset_ratio),
        "experiment": "E12_exp13_scaling_curve",
        "manifest_sha256": MANIFEST_SHA,
        "onnx_model_sha256": onnx_sha256,
        "patchcore_commit": UPSTREAM_COMMIT,
        "seed": CORESET_SEED,
        "split_lists_path": "experiments/exp13_scaling_curve/split_lists_nested.json",
        "split_lists_sha256": split_lists_sha256,
        "target_vectors": int(target_vectors),
        "tier_file_list_sha256": tier_file_list_sha256,
        "tier_id": tier_id,
        "tier_pct": int(tier_pct),
        "train_images_count": int(train_images_count),
        "train_split_fraction": float(tier_pct / 100.0),
        "train_split_policy": f"nested_{tier_pct}pct_seed{split_seed}",
        "train_split_seed": int(split_seed),
        "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
        "weights_sha256": WEIGHT_SHA,
    }
    if mode == "bc4prime":
        tiles_list = [list(t) for t in TILES_C]
        ident["config"]["tiles"] = tiles_list
        ident["tiles"] = tiles_list
    return ident


def save_summary(data: dict) -> None:
    tmp = SUMMARY_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, SUMMARY_PATH)


def load_existing_summary() -> dict:
    if SUMMARY_PATH.is_file():
        return json.loads(SUMMARY_PATH.read_text("utf-8"))
    return {}


def verify_gate80(tiers_record: dict) -> dict:
    """Hard gate: verify all 10 tier_80 banks match banks_config.json AND reference_thresholds.json."""
    banks_cfg = json.loads(BANKS_CONFIG_PATH.read_text("utf-8"))
    ref_th = json.loads(REF_THRESHOLDS_PATH.read_text("utf-8"))

    checks: dict[str, dict] = {}
    all_ok = True
    t80 = tiers_record.get("tier_80", {})
    for cat in CATEGORIES:
        for mode, cfg_slot, th_key in (
            ("m0prime", "center", "center224"),
            ("bc4prime", "four_window", "four_window_agg2"),
        ):
            rec = t80.get(cat, {}).get(mode)
            if not rec:
                checks[f"{cat}:{mode}"] = {"match": False, "reason": "missing_build_record"}
                all_ok = False
                continue
            actual_sha = rec["bank_file_sha256"]
            actual_vecs = int(rec["bank_vectors"])
            exp_cfg_sha = banks_cfg[cfg_slot]["categories"][cat]["bank_npy_sha256"]
            exp_cfg_vecs = int(banks_cfg[cfg_slot]["categories"][cat]["vectors"])
            exp_th_sha = ref_th["categories"][cat][th_key]["bank_sha256"]
            ok = (actual_sha == exp_cfg_sha == exp_th_sha) and (actual_vecs == exp_cfg_vecs)
            checks[f"{cat}:{mode}"] = {
                "match": ok,
                "actual_vectors": actual_vecs,
                "expected_vectors": exp_cfg_vecs,
                "actual_sha256": actual_sha,
                "expected_banks_config_sha256": exp_cfg_sha,
                "expected_reference_thresholds_sha256": exp_th_sha,
            }
            if not ok:
                all_ok = False
    return {
        "checked_at": now_iso(),
        "total_banks_checked": len(checks),
        "matched_count": sum(1 for v in checks.values() if v.get("match")),
        "passed": all_ok and len(checks) == 10,
        "details": checks,
    }


def safe_cleanup_cache() -> None:
    s = str(CACHE_DIR).strip()
    if not s:
        raise ValueError("Empty cache path")
    resolved = CACHE_DIR.resolve()
    home = Path.home().resolve()
    if resolved in (Path("/"), home) or home.is_relative_to(resolved):
        raise ValueError(f"Unsafe cleanup path: {resolved}")
    if resolved.parent != OUT_DIR.resolve() or resolved.name != ".feat_cache":
        raise ValueError(f"Refusing cleanup outside .feat_cache: {resolved}")
    if not (REPO_ROOT / ".git").exists():
        raise ValueError("Repo .git marker missing")
    if resolved.exists():
        shutil.rmtree(resolved)
        print(f"[{now_iso()}] Cleaned up temporary feature cache: {resolved}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=("gate80", "remaining", "all", "cleanup"), required=True)
    ap.add_argument("--workers", type=int, default=4, help="Workers for 1-time 100% ONNX extraction")
    ap.add_argument("--resume", action="store_true", help="Skip already verified banks")
    args = ap.parse_args()

    if args.stage == "cleanup":
        safe_cleanup_cache()
        return 0

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    if sha256_file(MANIFEST_CSV) != MANIFEST_SHA:
        raise ValueError("Manifest SHA-256 mismatch")
    if sha256_file(WEIGHTS_PATH) != WEIGHT_SHA:
        raise ValueError("Weights SHA-256 mismatch")
    verify_vendor_tree(VENDOR_ROOT, VENDOR_MANIFEST)
    onnx_sha = sha256_file(ONNX_MODEL_PATH)

    split_payload = json.loads(SPLIT_PATH.read_text("utf-8"))
    split_sha = sha256_file(SPLIT_PATH)
    split_seed = int(split_payload["seed"])
    assert split_seed == 42
    assert split_payload["all_tier80_match_exp8"] is True
    assert split_payload["all_strictly_nested"] is True

    delivered_ratios = load_delivered_ratios()

    # Safety: never write outside experiments/exp13_scaling_curve/banks/
    assert BANKS_ROOT.resolve().is_relative_to(OUT_DIR.resolve())
    BANKS_ROOT.mkdir(parents=True, exist_ok=True)

    summary = load_existing_summary()
    started_iso = summary.get("started_at", now_iso())
    tiers_record: dict[str, dict[str, dict]] = summary.get("tiers", {})
    extract_record: dict[str, dict] = summary.get("full100_extraction", {})

    if args.stage == "gate80":
        target_tiers = ("tier_80",)
    elif args.stage == "remaining":
        gate_prev = summary.get("gate80_check", {})
        if not gate_prev.get("passed"):
            raise RuntimeError("Refusing to run --stage remaining before --stage gate80 passes 10/10!")
        target_tiers = REMAINING_TIERS
    else:
        target_tiers = ("tier_80",) + REMAINING_TIERS

    # Pre-verify equal capacity across all 5 tiers x 5 categories
    for tid in TIER_IDS:
        for cat in CATEGORIES:
            n_tr = int(split_payload["categories"][cat]["tiers"][tid]["build_count"])
            v_c = int(n_tr * 784 * delivered_ratios[cat]["m0prime"])
            v_fw = int(n_tr * 3136 * delivered_ratios[cat]["bc4prime"])
            if v_c != v_fw:
                raise RuntimeError(f"Equal-capacity precheck failed for {tid}/{cat}: {v_c} != {v_fw}")

    # Load all sorted train rows per category once
    all_rows_by_cat: dict[str, list[dict]] = {}
    rel_to_idx_by_cat: dict[str, dict[str, int]] = {}
    for cat in CATEGORIES:
        rows = load_train_rows(cat)
        all_rows_by_cat[cat] = rows
        rel_to_idx_by_cat[cat] = {r["image"]: i for i, r in enumerate(rows)}

    t_all = time.perf_counter()

    def build_tier(tid: str) -> None:
        tiers_record.setdefault(tid, {})
        for mode in MODES:
            tiles_per_img = 1 if mode == "m0prime" else 4
            print(f"\n[{now_iso()}] === Building {tid} | mode={mode} ===", flush=True)
            for cat in CATEGORIES:
                tiers_record[tid].setdefault(cat, {})
                tier_info = split_payload["categories"][cat]["tiers"][tid]
                tier_pct = int(tier_info["tier_pct"])
                build_relpaths = list(tier_info["build_relpaths"])
                n_train = len(build_relpaths)
                n_cand = n_train * tiles_per_img * 784
                pct = delivered_ratios[cat][mode]
                target_vecs = int(n_cand * pct)

                identity = build_e12_identity(
                    mode,
                    tid,
                    tier_pct,
                    cat,
                    pct,
                    target_vecs,
                    onnx_sha,
                    train_images_count=n_train,
                    split_seed=split_seed,
                    split_lists_sha256=split_sha,
                    tier_file_list_sha256=tier_info["file_list_sha256"],
                )

                mode_dir = BANKS_ROOT / tid / cat / mode
                bank_dir = mode_dir / "bank"
                id_path = mode_dir / "run_identity.json"

                if args.resume and bank_dir.is_dir() and id_path.is_file():
                    existing_id = json.loads(id_path.read_text("utf-8"))
                    if existing_id == identity:
                        ver_bank, ver_meta = load_bank(bank_dir, identity)
                        if ver_bank.shape == (target_vecs, 1024):
                            print(
                                f"[{now_iso()}] [{tid}][{mode}][{cat}] RESUME verified: "
                                f"vecs={target_vecs:,}, sha={ver_meta['bank_file_sha256'][:16]}...",
                                flush=True,
                            )
                            tiers_record[tid][cat][mode] = {
                                "resumed": True,
                                "tier_id": tid,
                                "tier_pct": tier_pct,
                                "total_train_images": int(split_payload["categories"][cat]["total_train_good"]),
                                "build_train_images": n_train,
                                "candidate_patches": n_cand,
                                "coreset_ratio": pct,
                                "bank_vectors": target_vecs,
                                "bank_bytes": int((bank_dir / "bank.npy").stat().st_size),
                                "bank_file_sha256": ver_meta["bank_file_sha256"],
                                "bank_raw_sha256": ver_meta["bank_raw_sha256"],
                                "bank_relpath": (bank_dir / "bank.npy").relative_to(REPO_ROOT).as_posix(),
                                "coreset_seconds": ver_meta["statistics"].get("coreset_seconds"),
                                "build_seconds": ver_meta["statistics"].get("build_seconds"),
                            }
                            del ver_bank
                            gc.collect()
                            continue

                cat_t0 = time.perf_counter()
                cache_path, ext_full_s, cache_hit = ensure_full100_feat_cache(
                    cat, mode, all_rows_by_cat[cat], workers=args.workers
                )
                extract_record[f"{mode}:{cat}"] = {
                    "cache_file": cache_path.name,
                    "extract_full100_seconds": ext_full_s,
                    "reused_cache": cache_hit,
                }

                # Slice exact sorted indices for this tier
                idx_map = rel_to_idx_by_cat[cat]
                indices = [idx_map[rel] for rel in build_relpaths]
                assert indices == sorted(indices), f"Indices not sorted for {tid}/{cat}"

                mm = np.load(cache_path, mmap_mode="r")
                pool = np.empty((n_cand, 1024), dtype=np.float32)
                step = tiles_per_img * 784
                for out_i, src_i in enumerate(indices):
                    pool[out_i * step : (out_i + 1) * step] = mm[src_i]
                del mm

                print(
                    f"[{now_iso()}] [{tid}][{mode}][{cat}] Coreset: n_img={n_train}, "
                    f"cand={n_cand:,}, target={target_vecs:,}, pct={pct:.8f}",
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
                    "per_tile_patch_grid": [28, 28],
                    "tiles_per_image": tiles_per_img,
                    "train_images": int(n_train),
                    "train_split_policy": f"nested_{tier_pct}pct_seed{split_seed}",
                }
                meta = save_bank(bank_dir, bank, identity, stats)
                write_run_identity_atomic(id_path, identity)

                ver_bank, ver_meta = load_bank(bank_dir, json.loads(id_path.read_text("utf-8")))
                if ver_bank.shape != (target_vecs, 1024) or ver_meta["bank_file_sha256"] != meta["bank_file_sha256"]:
                    raise RuntimeError(f"Round-trip load_bank failed for {tid}/{mode}/{cat}")
                del bank, ver_bank
                gc.collect()

                rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
                tiers_record[tid][cat][mode] = {
                    "resumed": False,
                    "tier_id": tid,
                    "tier_pct": tier_pct,
                    "total_train_images": int(split_payload["categories"][cat]["total_train_good"]),
                    "build_train_images": n_train,
                    "candidate_patches": n_cand,
                    "coreset_ratio": pct,
                    "bank_vectors": target_vecs,
                    "bank_bytes": int((bank_dir / "bank.npy").stat().st_size),
                    "bank_file_sha256": meta["bank_file_sha256"],
                    "bank_raw_sha256": meta["bank_raw_sha256"],
                    "bank_relpath": (bank_dir / "bank.npy").relative_to(REPO_ROOT).as_posix(),
                    "coreset_seconds": float(cs_s),
                    "build_seconds": build_s,
                    "process_max_rss_mib": float(rss_mib),
                }
                print(
                    f"[{now_iso()}] [{tid}][{mode}][{cat}] VERIFIED in {build_s:.1f}s "
                    f"(cs={cs_s:.1f}s, rss={rss_mib:.0f}MiB) | sha={meta['bank_file_sha256']}",
                    flush=True,
                )

                save_summary(
                    {
                        "schema": "exp13-e12-bank-build-summary-v1",
                        "started_at": started_iso,
                        "updated_at": now_iso(),
                        "split_seed": split_seed,
                        "split_lists_path": "experiments/exp13_scaling_curve/split_lists_nested.json",
                        "split_lists_sha256": split_sha,
                        "bn_mode": BN_MODE,
                        "coreset_seed": CORESET_SEED,
                        "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
                        "weights_sha256": WEIGHT_SHA,
                        "manifest_sha256": MANIFEST_SHA,
                        "onnx_model_sha256": onnx_sha,
                        "patchcore_commit": UPSTREAM_COMMIT,
                        "delivered_coreset_ratios": delivered_ratios,
                        "banks_root": BANKS_ROOT.relative_to(REPO_ROOT).as_posix(),
                        "full100_extraction": extract_record,
                        "gate80_check": summary.get("gate80_check"),
                        "tiers": tiers_record,
                    }
                )

    for tid in target_tiers:
        build_tier(tid)
        if tid == "tier_80":
            gate = verify_gate80(tiers_record)
            summary["gate80_check"] = gate
            save_summary(
                {
                    "schema": "exp13-e12-bank-build-summary-v1",
                    "started_at": started_iso,
                    "updated_at": now_iso(),
                    "split_seed": split_seed,
                    "split_lists_path": "experiments/exp13_scaling_curve/split_lists_nested.json",
                    "split_lists_sha256": split_sha,
                    "bn_mode": BN_MODE,
                    "coreset_seed": CORESET_SEED,
                    "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
                    "weights_sha256": WEIGHT_SHA,
                    "manifest_sha256": MANIFEST_SHA,
                    "onnx_model_sha256": onnx_sha,
                    "patchcore_commit": UPSTREAM_COMMIT,
                    "delivered_coreset_ratios": delivered_ratios,
                    "banks_root": BANKS_ROOT.relative_to(REPO_ROOT).as_posix(),
                    "full100_extraction": extract_record,
                    "gate80_check": gate,
                    "tiers": tiers_record,
                }
            )
            print(
                f"\n[{now_iso()}] === GATE 80% CHECK: {gate['matched_count']}/10 matched | passed={gate['passed']} ===",
                flush=True,
            )
            for k, v in gate["details"].items():
                status = "MATCH" if v.get("match") else "MISMATCH"
                print(
                    f"  [{k:18s}] {status} | vecs={v.get('actual_vectors')}/{v.get('expected_vectors')} "
                    f"| sha={str(v.get('actual_sha256'))[:16]}...",
                    flush=True,
                )
            if not gate["passed"]:
                raise RuntimeError("HARD GATE FAILED: tier_80 bank.npy SHA-256 mismatch vs delivered banks! STOPPING.")

    # Check if all 50 banks complete
    all_50_done = all(
        (tid in tiers_record and cat in tiers_record[tid] and mode in tiers_record[tid][cat])
        for tid in TIER_IDS
        for cat in CATEGORIES
        for mode in MODES
    )
    tier_summary_totals: dict[str, dict] = {}
    for tid in TIER_IDS:
        if tid in tiers_record and all(
            cat in tiers_record[tid] and "m0prime" in tiers_record[tid][cat] and "bc4prime" in tiers_record[tid][cat]
            for cat in CATEGORIES
        ):
            m0_v = sum(int(tiers_record[tid][c]["m0prime"]["bank_vectors"]) for c in CATEGORIES)
            bc_v = sum(int(tiers_record[tid][c]["bc4prime"]["bank_vectors"]) for c in CATEGORIES)
            eq_all = all(
                int(tiers_record[tid][c]["m0prime"]["bank_vectors"])
                == int(tiers_record[tid][c]["bc4prime"]["bank_vectors"])
                for c in CATEGORIES
            )
            tier_summary_totals[tid] = {
                "build_images": sum(int(tiers_record[tid][c]["m0prime"]["build_train_images"]) for c in CATEGORIES),
                "m0prime_vectors": m0_v,
                "bc4prime_vectors": bc_v,
                "equal_capacity_all_5": eq_all,
            }

    final_summary = {
        "schema": "exp13-e12-bank-build-summary-v1",
        "started_at": started_iso,
        "updated_at": now_iso(),
        "finished_at": now_iso() if all_50_done else None,
        "stage_elapsed_seconds": float(time.perf_counter() - t_all),
        "all_50_banks_complete": all_50_done,
        "split_seed": split_seed,
        "split_lists_path": "experiments/exp13_scaling_curve/split_lists_nested.json",
        "split_lists_sha256": split_sha,
        "bn_mode": BN_MODE,
        "coreset_seed": CORESET_SEED,
        "use_backbone_rng_offset": USE_BACKBONE_RNG_OFFSET,
        "weights_sha256": WEIGHT_SHA,
        "manifest_sha256": MANIFEST_SHA,
        "onnx_model_sha256": onnx_sha,
        "patchcore_commit": UPSTREAM_COMMIT,
        "delivered_coreset_ratios": delivered_ratios,
        "banks_root": BANKS_ROOT.relative_to(REPO_ROOT).as_posix(),
        "full100_extraction": extract_record,
        "gate80_check": summary.get("gate80_check"),
        "tier_totals": tier_summary_totals,
        "tiers": tiers_record,
    }
    save_summary(final_summary)
    print(
        f"\n[{now_iso()}] Stage '{args.stage}' finished in {time.perf_counter() - t_all:.1f}s "
        f"| all_50_banks_complete={all_50_done}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
