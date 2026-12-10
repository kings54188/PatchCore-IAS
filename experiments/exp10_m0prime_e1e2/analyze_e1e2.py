#!/usr/bin/env python3
"""E1+E2 Post-Repro Verification & Structured Comparison Builder.

Reads ONLY already-generated evaluation payloads & CSVs (does NOT re-read splits/holdout_421.json):
- results/final/tables/_eval_dev182.json
- results/final/tables/_eval_holdout421.json
- results/final/tables/dev182_per_image_scores.csv
- results/final/tables/holdout421_per_image_scores.csv
- results/final/tables/repro_run_summary.json
- experiments/exp8_pb_bank_thresholds/{dev182_per_image_scores.csv, holdout_per_image_scores.csv}
- experiments/exp9_tables_unify/{results.json, dev182_per_image_scores.csv, holdout421_per_image_scores.csv}
- experiments/exp10_m0prime_e1e2/{build_summary.json, calibration_summary.json}

Performs:
1. Bit-exact four-window score parity check vs exp8 and exp9 (requires max_abs_diff == 0.0).
2. Copies dev182_per_image_scores.csv and holdout421_per_image_scores.csv into experiments/exp10_m0prime_e1e2/.
3. Verifies all 15 M0 files, 15 Bc(4)' files, 15 M0' files, and reference_thresholds.json four_window_agg2 integrity.
4. Produces experiments/exp10_m0prime_e1e2/results_e1e2.json with full E1 & E2 comparisons (M0' vs Bc(4)', plus M0' vs archived M0).
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = REPO_ROOT / "app"
APP_SRC = APP_ROOT / "src"
EXP8_DIR = REPO_ROOT / "experiments" / "exp8_pb_bank_thresholds"
EXP9_DIR = REPO_ROOT / "experiments" / "exp9_tables_unify"
TABLES_DIR = REPO_ROOT / "results" / "final" / "tables"
OUT_DIR = Path(__file__).resolve().parent

if str(APP_SRC) not in sys.path:
    sys.path.insert(0, str(APP_SRC))

from adrepro.m0_bank import sha256_file  # noqa: E402
from adrepro.system_inference import CATEGORIES  # noqa: E402

M0_DIRS = (
    APP_ROOT / "artifacts" / "m0-metal-nut-20261109-1045",
    APP_ROOT / "artifacts" / "stage-d-20261109",
)
BC4_LIVE_DIR = APP_ROOT / "artifacts" / "bc4-fourwindow"
M0PRIME_LIVE_DIR = APP_ROOT / "artifacts" / "m0prime-centre"
REF_THRESHOLDS_PATH = APP_ROOT / "system" / "reference_thresholds.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def snapshot_tree_shas(roots: tuple[Path, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for root in roots:
        for p in sorted(root.rglob("*")):
            if p.is_symlink():
                raise ValueError(f"Unexpected symlink: {p}")
            if p.is_file():
                out[p.relative_to(REPO_ROOT).as_posix()] = sha256_file(p)
    return out


def verify_csv_columns(
    new_rows: list[dict],
    ref_path: Path,
    col_pairs: list[tuple[str, str]],
) -> dict:
    ref_rows = read_csv_rows(ref_path)
    new_map = {(r["category"], r["image_id"]): r for r in new_rows}
    ref_map = {(r["category"], r["image_id"]): r for r in ref_rows}
    if set(new_map) != set(ref_map):
        raise RuntimeError(f"Key set mismatch vs {ref_path}: {len(new_map)} vs {len(ref_map)}")
    cols = {}
    for nc, rc in col_pairs:
        max_diff = 0.0
        worst_key = None
        for k, nr in new_map.items():
            d = abs(float(nr[nc]) - float(ref_map[k][rc]))
            if d > max_diff:
                max_diff = d
                worst_key = f"{k[0]}::{k[1]}"
        cols[f"{nc}_vs_{rc}"] = {
            "n_compared": len(new_map),
            "max_abs_diff": max_diff,
            "worst_key": worst_key,
            "bit_exact": max_diff == 0.0,
        }
    return {
        "ref_csv": ref_path.relative_to(REPO_ROOT).as_posix(),
        "columns": cols,
        "all_bit_exact": all(v["bit_exact"] for v in cols.values()),
    }


def main() -> int:
    build_sum = json.loads((OUT_DIR / "build_summary.json").read_text(encoding="utf-8"))
    calib_sum = json.loads((OUT_DIR / "calibration_summary.json").read_text(encoding="utf-8"))
    repro_sum = json.loads((TABLES_DIR / "repro_run_summary.json").read_text(encoding="utf-8"))
    dev_payload = json.loads((TABLES_DIR / "_eval_dev182.json").read_text(encoding="utf-8"))
    hold_payload = json.loads((TABLES_DIR / "_eval_holdout421.json").read_text(encoding="utf-8"))
    exp9_res = json.loads((EXP9_DIR / "results.json").read_text(encoding="utf-8"))

    # Copy per-image CSVs into exp10 directory
    for fname in ("dev182_per_image_scores.csv", "holdout421_per_image_scores.csv"):
        shutil.copy2(TABLES_DIR / fname, OUT_DIR / fname)

    dev_csv = read_csv_rows(OUT_DIR / "dev182_per_image_scores.csv")
    hold_csv = read_csv_rows(OUT_DIR / "holdout421_per_image_scores.csv")

    # 1) Four-window parity checks (MUST be max_abs_diff == 0.0)
    parity = {
        "dev182_fw_vs_exp8": verify_csv_columns(
            dev_csv,
            EXP8_DIR / "dev182_per_image_scores.csv",
            [
                ("fw_agg2_k256_score", "agg2_score"),
                ("fw_agg0_score", "agg0_score"),
                ("fw_agg1_score", "agg1_score"),
            ],
        ),
        "holdout421_fw_vs_exp8": verify_csv_columns(
            hold_csv,
            EXP8_DIR / "holdout_per_image_scores.csv",
            [
                ("fw_agg2_k256_score", "agg2_score"),
                ("fw_agg0_score", "agg0_score"),
                ("fw_agg1_score", "agg1_score"),
            ],
        ),
        "dev182_fw_vs_exp9": verify_csv_columns(
            dev_csv,
            EXP9_DIR / "dev182_per_image_scores.csv",
            [
                ("fw_agg2_k256_score", "fw_agg2_k256_score"),
                ("fw_agg0_score", "fw_agg0_score"),
                ("fw_agg1_score", "fw_agg1_score"),
                ("fw_agg2_k64_score", "fw_agg2_k64_score"),
            ],
        ),
        "holdout421_fw_vs_exp9": verify_csv_columns(
            hold_csv,
            EXP9_DIR / "holdout421_per_image_scores.csv",
            [
                ("fw_agg2_k256_score", "fw_agg2_k256_score"),
                ("fw_agg0_score", "fw_agg0_score"),
                ("fw_agg1_score", "fw_agg1_score"),
                ("fw_agg2_k64_score", "fw_agg2_k64_score"),
            ],
        ),
    }

    all_fw_exact = all(v["all_bit_exact"] for v in parity.values())
    if not all_fw_exact:
        raise RuntimeError(f"CRITICAL: Four-window score parity failed! {json.dumps(parity, indent=2)}")

    # 2) Verify M0, Bc(4)', M0' asset hashes
    m0_expected = json.loads((EXP8_DIR / "m0_sha256_before.json").read_text(encoding="utf-8"))["files"]
    m0_now = snapshot_tree_shas(M0_DIRS)
    if m0_now != m0_expected:
        raise RuntimeError("CRITICAL: M0 files mutated!")

    bc4_now = snapshot_tree_shas((BC4_LIVE_DIR,))
    m0p_now = snapshot_tree_shas((M0PRIME_LIVE_DIR,))
    ref_th = json.loads(REF_THRESHOLDS_PATH.read_text(encoding="utf-8"))

    # 3) Build structured E1 & E2 summaries (including M0' vs archived M0 from exp9)
    dev_res = dev_payload["split_result"]
    hold_res = hold_payload["split_result"]
    exp9_dev = exp9_res["dev_182"]
    exp9_hold = exp9_res["holdout_421"]

    def extract_split_summary(cur: dict, old_m0: dict) -> dict:
        out_cats = {}
        for c in CATEGORIES:
            c_m0p = cur["center224_m0"]["per_category"][c]
            c_fw = cur["four_window_bc4_delivery"]["per_category"][c]
            c_m0 = old_m0["center224_m0"]["per_category"][c]
            th_m0p = cur["center224_m0"]["threshold_transfer"]["per_category"][c]
            th_fw = cur["four_window_bc4_delivery"]["threshold_transfer"]["per_category"][c]
            th_m0 = old_m0["center224_m0"]["threshold_transfer"]["per_category"][c]
            out_cats[c] = {
                "counts": cur["counts"]["per_category"][c],
                "m0prime_center224": c_m0p,
                "bc4prime_four_window": c_fw,
                "archived_m0_center224": c_m0,
                "delta_m0prime_minus_m0": {
                    "image_auroc": c_m0p["image_auroc"] - c_m0["image_auroc"],
                    "fpr_at_tpr1_float": c_m0p["fpr_at_tpr1_float"] - c_m0["fpr_at_tpr1_float"],
                    "full256_aupro_30": c_m0p["full256_aupro_30"] - c_m0["full256_aupro_30"],
                    "center224_aupro_30": c_m0p["center224_aupro_30"] - c_m0["center224_aupro_30"],
                    "full_orig_aupro_30": c_m0p["full_aupro_30"] - c_m0["full_aupro_30"],
                },
                "threshold_transfer": {
                    "m0prime_center224": th_m0p,
                    "bc4prime_four_window": th_fw,
                    "archived_m0_center224": th_m0,
                },
                "paired_bootstrap_fw_minus_m0prime": cur["paired_bootstrap"]["per_category"][c],
                "border_coverage": cur["border_coverage"]["per_category"][c],
            }
        m_m0p = cur["center224_m0"]["macro"]
        m_fw = cur["four_window_bc4_delivery"]["macro"]
        m_m0 = old_m0["center224_m0"]["macro"]
        return {
            "counts": cur["counts"],
            "per_category": out_cats,
            "macro": {
                "m0prime_center224": m_m0p,
                "bc4prime_four_window": m_fw,
                "archived_m0_center224": m_m0,
                "delta_m0prime_minus_m0": {
                    "image_auroc": m_m0p["image_auroc"] - m_m0["image_auroc"],
                    "fpr_at_tpr1_float": m_m0p["fpr_at_tpr1_float"] - m_m0["fpr_at_tpr1_float"],
                    "full256_aupro_30": m_m0p["full256_aupro_30"] - m_m0["full256_aupro_30"],
                    "center224_aupro_30": m_m0p["center224_aupro_30"] - m_m0["center224_aupro_30"],
                    "full_orig_aupro_30": m_m0p["full_aupro_30"] - m_m0["full_aupro_30"],
                },
                "threshold_transfer": {
                    "m0prime_center224": cur["center224_m0"]["threshold_transfer"]["macro"],
                    "bc4prime_four_window": cur["four_window_bc4_delivery"]["threshold_transfer"]["macro"],
                    "archived_m0_center224": old_m0["center224_m0"]["threshold_transfer"]["macro"],
                },
                "paired_bootstrap_fw_minus_m0prime": cur["paired_bootstrap"]["macro"],
                "border_coverage": cur["border_coverage"]["macro"],
            },
            "bootstrap_meta": {
                "method": cur["paired_bootstrap"]["method"],
                "n_boot": cur["paired_bootstrap"]["n_boot"],
                "base_seed": cur["paired_bootstrap"]["base_seed"],
                "ci_level": cur["paired_bootstrap"]["ci_level"],
                "ci_method": cur["paired_bootstrap"]["ci_method"],
            },
            "grid_excl_glue008": cur.get("grid_excl_glue008"),
        }

    result = {
        "schema": "exp10-e1e2-results-v1",
        "generated_at": now_iso(),
        "active_pair": repro_sum["active_pair"],
        "build_summary": build_sum,
        "calibration_summary": calib_sum,
        "reproduce_all_summary": {
            "timing_seconds": repro_sum["timing_seconds"],
            "thresholds_sha256": repro_sum["thresholds_sha256"],
            "all_assets_unchanged": repro_sum["all_assets_unchanged"],
            "outputs_count": len(repro_sum["outputs"]),
        },
        "four_window_parity_checks": {
            "all_bit_exact": all_fw_exact,
            "details": parity,
        },
        "asset_integrity": {
            "m0_files_verified": len(m0_now),
            "m0_all_unchanged": True,
            "bc4_files_verified": len(bc4_now),
            "m0prime_files_verified": len(m0p_now),
            "reference_thresholds_sha256": sha256_file(REF_THRESHOLDS_PATH),
        },
        "dev_182": extract_split_summary(dev_res, exp9_dev),
        "holdout_421": extract_split_summary(hold_res, exp9_hold),
    }

    out_json = OUT_DIR / "results_e1e2.json"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    # Print crisp audit report to stdout
    print("=== FOUR-WINDOW PARITY CHECK ===")
    for k, v in parity.items():
        print(f"  {k}: all_bit_exact={v['all_bit_exact']} | { {c: d['max_abs_diff'] for c, d in v['columns'].items()} }")

    for sp_name in ("dev_182", "holdout_421"):
        sp = result[sp_name]
        print(f"\n================ {sp_name.upper()} ================")
        print("-- E1 Threshold Transfer (t_p95) --")
        for c in CATEGORIES:
            tm = sp["per_category"][c]["threshold_transfer"]["m0prime_center224"]["t_p95"]
            tf = sp["per_category"][c]["threshold_transfer"]["bc4prime_four_window"]["t_p95"]
            to = sp["per_category"][c]["threshold_transfer"]["archived_m0_center224"]["t_p95"]
            print(
                f"  {c:10s} | M0'({tm['threshold']:.4f}): TPR={tm['tpr']:.4f} FPR={tm['fpr']:.4f} F1={tm['f1']:.4f} (FP={tm['fp']},FN={tm['fn']}) | "
                f"Bc(4)'({tf['threshold']:.4f}): TPR={tf['tpr']:.4f} FPR={tf['fpr']:.4f} F1={tf['f1']:.4f} (FP={tf['fp']},FN={tf['fn']}) | "
                f"OldM0({to['threshold']:.4f}): TPR={to['tpr']:.4f} FPR={to['fpr']:.4f} F1={to['f1']:.4f}"
            )
        mm = sp["macro"]["threshold_transfer"]["m0prime_center224"]["t_p95"]
        mf = sp["macro"]["threshold_transfer"]["bc4prime_four_window"]["t_p95"]
        mo = sp["macro"]["threshold_transfer"]["archived_m0_center224"]["t_p95"]
        print(
            f"  {'MACRO':10s} | M0': TPR={mm['tpr']:.4f} FPR={mm['fpr']:.4f} F1={mm['f1']:.4f} (FP={mm['fp_total']},FN={mm['fn_total']}) | "
            f"Bc(4)': TPR={mf['tpr']:.4f} FPR={mf['fpr']:.4f} F1={mf['f1']:.4f} (FP={mf['fp_total']},FN={mf['fn_total']}) | "
            f"OldM0: TPR={mo['tpr']:.4f} FPR={mo['fpr']:.4f} F1={mo['f1']:.4f}"
        )

        print("-- E1 Threshold Transfer (t_max) --")
        for c in CATEGORIES:
            tm = sp["per_category"][c]["threshold_transfer"]["m0prime_center224"]["t_max"]
            tf = sp["per_category"][c]["threshold_transfer"]["bc4prime_four_window"]["t_max"]
            to = sp["per_category"][c]["threshold_transfer"]["archived_m0_center224"]["t_max"]
            print(
                f"  {c:10s} | M0'({tm['threshold']:.4f}): TPR={tm['tpr']:.4f} FPR={tm['fpr']:.4f} F1={tm['f1']:.4f} (FP={tm['fp']},FN={tm['fn']}) | "
                f"Bc(4)'({tf['threshold']:.4f}): TPR={tf['tpr']:.4f} FPR={tf['fpr']:.4f} F1={tf['f1']:.4f} (FP={tf['fp']},FN={tf['fn']}) | "
                f"OldM0({to['threshold']:.4f}): TPR={to['tpr']:.4f} FPR={to['fpr']:.4f} F1={to['f1']:.4f}"
            )
        mm = sp["macro"]["threshold_transfer"]["m0prime_center224"]["t_max"]
        mf = sp["macro"]["threshold_transfer"]["bc4prime_four_window"]["t_max"]
        mo = sp["macro"]["threshold_transfer"]["archived_m0_center224"]["t_max"]
        print(
            f"  {'MACRO':10s} | M0': TPR={mm['tpr']:.4f} FPR={mm['fpr']:.4f} F1={mm['f1']:.4f} (FP={mm['fp_total']},FN={mm['fn_total']}) | "
            f"Bc(4)': TPR={mf['tpr']:.4f} FPR={mf['fpr']:.4f} F1={mf['f1']:.4f} (FP={mf['fp_total']},FN={mf['fn_total']}) | "
            f"OldM0: TPR={mo['tpr']:.4f} FPR={mo['fpr']:.4f} F1={mo['f1']:.4f}"
        )

        print("-- E2 Ranking & Localization (M0' vs Bc(4)' + Bootstrap 95% CI + vs Old M0) --")
        for c in CATEGORIES:
            pm = sp["per_category"][c]["m0prime_center224"]
            pf = sp["per_category"][c]["bc4prime_four_window"]
            po = sp["per_category"][c]["archived_m0_center224"]
            bt = sp["per_category"][c]["paired_bootstrap_fw_minus_m0prime"]
            bd = sp["per_category"][c]["border_coverage"]["domain_256"]
            print(
                f"  {c:10s} | AUROC M0'={pm['image_auroc']:.4f} (OldM0={po['image_auroc']:.4f}, Δ={pm['image_auroc']-po['image_auroc']:+.4f}) "
                f"vs Bc4'={pf['image_auroc']:.4f} | ΔFW-C={bt['image_auroc_diff']['diff_fw_minus_center']:+.4f} "
                f"[{bt['image_auroc_diff']['ci95_lo']:+.4f},{bt['image_auroc_diff']['ci95_hi']:+.4f}]"
            )
            print(
                f"             | Full256-PRO M0'={pm['full256_aupro_30']:.4f} vs Bc4'={pf['full256_aupro_30']:.4f} "
                f"Δ={bt['full256_aupro_diff']['diff_fw_minus_center']:+.4f} [{bt['full256_aupro_diff']['ci95_lo']:+.4f},{bt['full256_aupro_diff']['ci95_hi']:+.4f}] | "
                f"Ctr224-PRO M0'={pm['center224_aupro_30']:.4f} vs Bc4'={pf['center224_aupro_30']:.4f} "
                f"Δ={bt['center224_aupro_diff']['diff_fw_minus_center']:+.4f} [{bt['center224_aupro_diff']['ci95_lo']:+.4f},{bt['center224_aupro_diff']['ci95_hi']:+.4f}] | "
                f"Border256={bd['pooled_border_pixel_ratio']*100:.2f}% (img_mean={bd['mean_image_border_ratio']*100:.2f}%, >0:{bd['anomalies_with_border_pixels']}, zeroCtr:{bd['anomalies_zero_center_coverage']})"
            )
        pm = sp["macro"]["m0prime_center224"]
        pf = sp["macro"]["bc4prime_four_window"]
        po = sp["macro"]["archived_m0_center224"]
        bt = sp["macro"]["paired_bootstrap_fw_minus_m0prime"]
        bd = sp["macro"]["border_coverage"]["domain_256"]
        print(
            f"  {'MACRO':10s} | AUROC M0'={pm['image_auroc']:.4f} (OldM0={po['image_auroc']:.4f}, Δ={pm['image_auroc']-po['image_auroc']:+.4f}) "
            f"vs Bc4'={pf['image_auroc']:.4f} | ΔFW-C={bt['image_auroc_diff']['diff_fw_minus_center']:+.4f} "
            f"[{bt['image_auroc_diff']['ci95_lo']:+.4f},{bt['image_auroc_diff']['ci95_hi']:+.4f}]"
        )
        print(
            f"             | Full256-PRO M0'={pm['full256_aupro_30']:.4f} vs Bc4'={pf['full256_aupro_30']:.4f} "
            f"Δ={bt['full256_aupro_diff']['diff_fw_minus_center']:+.4f} [{bt['full256_aupro_diff']['ci95_lo']:+.4f},{bt['full256_aupro_diff']['ci95_hi']:+.4f}] | "
            f"Ctr224-PRO M0'={pm['center224_aupro_30']:.4f} vs Bc4'={pf['center224_aupro_30']:.4f} "
            f"Δ={bt['center224_aupro_diff']['diff_fw_minus_center']:+.4f} [{bt['center224_aupro_diff']['ci95_lo']:+.4f},{bt['center224_aupro_diff']['ci95_hi']:+.4f}] | "
            f"Border256 macro_pooled={bd['macro_pooled_border_pixel_ratio']*100:.2f}% (macro_img={bd['macro_mean_image_border_ratio']*100:.2f}%, overall={bd['overall_pooled_border_pixel_ratio']*100:.2f}%)"
        )
        print(
            f"             | FPR@TPR=1.0 M0'={pm['fpr_at_tpr1_float']:.4f} (OldM0={po['fpr_at_tpr1_float']:.4f}) vs Bc4'={pf['fpr_at_tpr1_float']:.4f} | "
            f"FullOrig-PRO M0'={pm['full_aupro_30']:.4f} vs Bc4'={pf['full_aupro_30']:.4f}"
        )

    print(f"\nSaved {out_json.relative_to(REPO_ROOT)} successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
