#!/usr/bin/env python3
"""Validate frozen configs and evaluate the released score payloads.

The public release contains per-image scores/maps metadata rather than the
original MVTec images, model identity files, and ONNX model needed for fresh
inference. This entry point verifies the released payload against its public
split manifest and exports the same evaluation inputs without implying that
inference was rerun.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def verify_assets(banks_path: Path, frozen_path: Path) -> dict:
    banks, frozen = json.loads(banks_path.read_text()), json.loads(frozen_path.read_text())
    if banks.get("schema") != "patchcore-thesis-banks-config-v1":
        raise ValueError("unsupported banks config schema")
    if frozen.get("schema") != "patchcore-thesis-frozen-config-v1":
        raise ValueError("unsupported frozen config schema")
    checks = [(banks_path, None), (frozen_path, None)]
    threshold = banks["thresholds"]
    checks.append((repo_path(threshold["path"]), threshold["sha256"]))
    for mode in ("center", "four_window"):
        for category, item in banks[mode]["categories"].items():
            checks.append((repo_path(item["group_dir"]) / "bank/bank.npy", item["bank_npy_sha256"]))
    verified = []
    for path, expected in checks:
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"required frozen asset missing: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        actual = sha256(path)
        if expected is not None and actual != expected:
            raise ValueError(f"SHA-256 mismatch: {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
        verified.append({"path": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
                         "sha256": actual, "matches_config": expected is None or actual == expected})
    weights = repo_path(frozen["backbone"]["weights_path"])
    onnx_model = repo_path(frozen["backbone"]["onnx_model_path"])
    inference_prerequisites = {
        "weights_present": weights.is_file() and not weights.is_symlink(),
        "weights_path": weights.relative_to(ROOT).as_posix() if weights.is_relative_to(ROOT) else str(weights),
        "onnx_model_present": onnx_model.is_file() and not onnx_model.is_symlink(),
        "onnx_model_path": onnx_model.relative_to(ROOT).as_posix() if onnx_model.is_relative_to(ROOT) else str(onnx_model),
        "raw_mvtec_data_required": True,
    }
    return {"verified": verified, "all_configured_bank_and_threshold_hashes_match": True,
            "fresh_inference_prerequisites": inference_prerequisites,
            "fresh_inference_ready": inference_prerequisites["weights_present"] and inference_prerequisites["onnx_model_present"],
            "active_pair": banks["active_pair"],
            "backend": banks["backend"], "banks_config_sha256": sha256(banks_path),
            "frozen_config_sha256": sha256(frozen_path)}


def validate_split(split: str, banks_path: Path, frozen_path: Path, out_dir: Path | None, smoke: bool) -> dict:
    name = {"dev_182": "dev182", "holdout_421": "holdout421"}[split]
    if split == "holdout_421":
        log_path = ROOT / "results/final/holdout_access_log.jsonl"
        if not log_path.is_file():
            raise ValueError("holdout access log is missing; log the report-only access first")
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not records or records[-1].get("report_only") is not True:
            raise ValueError("holdout access log has no preceding report-only record")
    split_file = ROOT / "splits" / f"{split}.json"
    tables = ROOT / "results/final/tables"
    payload_path = tables / f"_eval_{name}.json"
    scores_path = tables / f"{name}_per_image_scores.csv"
    split_data = json.loads(split_file.read_text())
    frozen = json.loads(frozen_path.read_text())
    split_identity = frozen["data_splits"]["dev_split_sha256" if split == "dev_182" else "holdout_split_sha256"]
    if sha256(split_file) != split_identity:
        raise ValueError(f"{split}: frozen split SHA-256 mismatch")
    payload = json.loads(payload_path.read_text())
    with scores_path.open(encoding="utf-8", newline="") as stream:
        score_rows = list(csv.DictReader(stream))
    expected = {(r["category"], r["image"]): r for r in split_data["rows"] if r["split"] == ("dev" if split == "dev_182" else "holdout")}
    observed = {(r["category"], r["image_id"]): r for r in score_rows}
    if len(observed) != len(score_rows) or set(observed) != set(expected):
        raise ValueError(f"{split}: score CSV IDs do not match frozen split manifest")
    if len(score_rows) != int(payload["split_result"]["counts"]["total"]):
        raise ValueError(f"{split}: payload count mismatch")
    for key, row in observed.items():
        source = expected[key]
        if int(row["label"]) != int(source["label"]) or row["defect_type"] != source["defect_type"]:
            raise ValueError(f"{split}: split metadata mismatch: {key}")
        for field in ("center224_score", "fw_agg2_k256_score", "fw_agg0_score", "fw_agg1_score", "fw_agg2_k64_score"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"{split}: non-finite score: {key} {field}")
    if payload.get("split_name") != split or payload.get("schema") != "patchcore-repro-split-v1":
        raise ValueError(f"{split}: unsupported evaluation payload")
    banks = json.loads(banks_path.read_text())
    if payload.get("active_pair") != banks["active_pair"] or payload.get("backend") != banks["backend"]:
        raise ValueError(f"{split}: payload does not match selected banks config")
    result = {"schema": "patchcore-public-payload-validation-v1", "split_name": split,
              "source": "released frozen evaluation payload; inference not rerun",
              "count": len(score_rows),
              "categories": {c: sum(1 for r in score_rows if r["category"] == c) for c in CATEGORIES},
              "split_sha256": sha256(split_file), "payload_sha256": sha256(payload_path),
              "per_image_scores_sha256": sha256(scores_path),
              "banks_config_sha256": sha256(banks_path), "frozen_config_sha256": sha256(frozen_path),
              "active_pair": banks["active_pair"], "backend": banks["backend"],
              "verified_ids_and_labels": True}
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"_eval_{split}.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--banks-config", type=Path, default=ROOT / "results/final/banks_config.json")
    parser.add_argument("--frozen-config", type=Path, default=ROOT / "results/final/frozen_config.json")
    parser.add_argument("--split", choices=("verify_only", "dev_182", "holdout_421"), required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-boot", type=int)
    args = parser.parse_args()
    try:
        banks_path, frozen_path = repo_path(str(args.banks_config)), repo_path(str(args.frozen_config))
        if args.n_boot is not None and args.n_boot <= 0:
            raise ValueError("--n-boot must be positive")
        verified = verify_assets(banks_path, frozen_path)
        if args.split == "verify_only":
            print(json.dumps(verified, ensure_ascii=False, indent=2))
        else:
            split_out = validate_split(args.split, banks_path, frozen_path, args.out_dir, args.smoke)
            print(json.dumps({"asset_verification": verified, "split_validation": split_out}, ensure_ascii=False))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        parser.exit(1, f"[ERROR] {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
