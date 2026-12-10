#!/usr/bin/env python3
"""Aggregate all E7 (P-D) benchmark raw measurements into summary_stats.json.

All numbers are computed directly from raw CSV/JSON measurement outputs without
manual modification:
  - holdout421_segmented_raw.csv + holdout421_segmented_meta.json
  - dev182_segmented_raw.csv + dev182_segmented_meta.json
  - http_e2e_raw.csv + http_e2e_meta.json
  - switch_memory_raw.json

Statistical protocol:
  - Primary summary ("repeat_median"): for each repeat r in {1, 2, 3}, compute
    distribution metrics (mean, p50, p95, p99, std[ddof=1]) over the n unique
    images; report the median across the 3 repeats as point estimate plus
    [min, max] across the 3 repeats as batch-to-batch fluctuation.
  - Secondary check ("per_image_median"): take per-image median across the 3
    repeats first, then compute distribution metrics over the n unique images.
  - Categories/subsets with n < 30 flag p95_valid=False (e.g., dev_182 grid n=23).
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")
PROTOCOLS = ("center224", "four_window_agg2")

SEG_METRICS = (
    "preprocess_ms",
    "io_decode_ms",
    "resize_norm_ms",
    "backbone_ms",
    "ort_forward_ms",
    "patch_embed_ms",
    "scoring_ms",
    "faiss_nn_ms",
    "seg_smooth_ms",
    "aggregation_ms",
    "decision_ms",
    "fn_e2e_ms",
    "predict_stage_ms",
    "model_core_ms",
    "segment_sum_ms",
    "residual_ms",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def dist_stats(arr: list[float] | np.ndarray) -> dict:
    a = np.asarray(arr, dtype=np.float64)
    n = int(a.size)
    std_val = float(np.std(a, ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "p95_valid": n >= 30,
        "mean": float(np.mean(a)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)) if n >= 30 else None,
        "p99": float(np.percentile(a, 99)) if n >= 30 else None,
        "p95_raw": float(np.percentile(a, 95)),
        "p99_raw": float(np.percentile(a, 99)),
        "std": std_val,
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def summarize_by_repeats(rows: list[dict], metric: str, repeats: tuple[int, ...] = (1, 2, 3)) -> dict:
    by_rep: dict[int, list[float]] = {r: [] for r in repeats}
    by_img: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        rep = int(row["repeat"])
        val = float(row[metric])
        by_rep[rep].append(val)
        by_img[(row["category"], row["image"])].append(val)

    per_rep_stats = {str(r): dist_stats(by_rep[r]) for r in repeats}
    n_unique = len(by_img)
    p95_valid = n_unique >= 30

    agg: dict[str, object] = {
        "n": n_unique,
        "repeats": len(repeats),
        "p95_valid": p95_valid,
    }
    for stat_k in ("mean", "p50", "p95", "p99", "std"):
        vals = [per_rep_stats[str(r)][stat_k] for r in repeats]
        if any(v is None for v in vals):
            agg[stat_k] = None
            agg[f"{stat_k}_rep_range"] = None
            agg[f"{stat_k}_by_rep"] = vals
        else:
            fvals = [float(v) for v in vals]
            agg[stat_k] = float(np.median(fvals))
            agg[f"{stat_k}_rep_range"] = [float(min(fvals)), float(max(fvals))]
            agg[f"{stat_k}_rep_spread"] = float(max(fvals) - min(fvals))
            agg[f"{stat_k}_rep_cv_pct"] = (
                float(np.std(fvals, ddof=1) / np.mean(fvals) * 100.0)
                if np.mean(fvals) > 0 and len(fvals) > 1
                else 0.0
            )
            agg[f"{stat_k}_by_rep"] = fvals

    img_medians = [float(np.median(v)) for v in by_img.values()]
    agg["per_image_median_dist"] = dist_stats(img_medians)
    return agg


def summarize_segmented_dataset(csv_path: Path, meta_path: Path) -> dict:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    out: dict = {
        "meta_file": str(meta_path.relative_to(REPO_ROOT)),
        "csv_file": str(csv_path.relative_to(REPO_ROOT)),
        "total_images": meta["total_images"],
        "repeats": meta["repeats"],
        "total_rows": len(rows),
        "counts_per_category": meta["counts_per_category"],
        "started_at": meta["started_at"],
        "finished_at": meta["finished_at"],
        "wall_seconds": meta["wall_seconds"],
        "loadavg_start": meta["loadavg_start"],
        "loadavg_end": meta["loadavg_end"],
        "by_protocol": {},
        "ratios_fw_over_center": {},
    }

    for proto in PROTOCOLS:
        p_rows = [r for r in rows if r["protocol"] == proto]
        proto_dict = {
            "overall": {m: summarize_by_repeats(p_rows, m) for m in SEG_METRICS},
            "per_category": {},
        }
        for cat in CATEGORIES:
            c_rows = [r for r in p_rows if r["category"] == cat]
            proto_dict["per_category"][cat] = {m: summarize_by_repeats(c_rows, m) for m in SEG_METRICS}
        out["by_protocol"][proto] = proto_dict

    # Compute FW / Center ratios per repeat (point estimate = median of 3 repeat ratios, range = [min, max])
    def compute_ratios(c_dict: dict, f_dict: dict) -> dict:
        res = {}
        for metric in ("predict_stage_ms", "model_core_ms", "fn_e2e_ms", "backbone_ms", "scoring_ms", "preprocess_ms"):
            m_res = {}
            for stat_k in ("mean", "p50", "p95"):
                c_reps = c_dict[metric][f"{stat_k}_by_rep"]
                f_reps = f_dict[metric][f"{stat_k}_by_rep"]
                if c_reps is None or f_reps is None or any(v is None or v == 0 for v in c_reps) or any(v is None for v in f_reps):
                    m_res[stat_k] = None
                    continue
                ratios = [float(fv) / float(cv) for cv, fv in zip(c_reps, f_reps, strict=True)]
                m_res[stat_k] = {
                    "median": float(np.median(ratios)),
                    "range": [float(min(ratios)), float(max(ratios))],
                    "by_rep": ratios,
                    "ratio_of_medians": float(f_dict[metric][stat_k]) / float(c_dict[metric][stat_k]),
                }
            res[metric] = m_res
        return res

    out["ratios_fw_over_center"]["overall"] = compute_ratios(
        out["by_protocol"]["center224"]["overall"],
        out["by_protocol"]["four_window_agg2"]["overall"],
    )
    out["ratios_fw_over_center"]["per_category"] = {
        cat: compute_ratios(
            out["by_protocol"]["center224"]["per_category"][cat],
            out["by_protocol"]["four_window_agg2"]["per_category"][cat],
        )
        for cat in CATEGORIES
    }
    return out


def summarize_http_and_paired(
    http_csv: Path, http_meta: Path, holdout_csv: Path
) -> dict:
    with http_csv.open("r", encoding="utf-8", newline="") as fh:
        h_rows = list(csv.DictReader(fh))
    h_meta = json.loads(http_meta.read_text(encoding="utf-8"))

    with holdout_csv.open("r", encoding="utf-8", newline="") as fh:
        s_rows = list(csv.DictReader(fh))

    # Index holdout segmented rows by (protocol, category, image, repeat)
    seg_index: dict[tuple[str, str, str, int], dict] = {}
    for r in s_rows:
        seg_index[(r["protocol"], r["category"], r["image"], int(r["repeat"]))] = r

    # Verify exact score parity on all 900 HTTP rows vs segmented holdout rows
    score_diffs = []
    paired_rows: list[dict] = []
    for hr in h_rows:
        key = (hr["protocol"], hr["category"], hr["image"], int(hr["repeat"]))
        sr = seg_index[key]
        sdiff = abs(float(hr["score"]) - float(sr["score"]))
        score_diffs.append(sdiff)
        paired_rows.append(
            {
                **hr,
                "fn_e2e_ms": float(sr["fn_e2e_ms"]),
                "predict_stage_ms": float(sr["predict_stage_ms"]),
                "io_decode_ms": float(sr["io_decode_ms"]),
                "http_minus_fn_e2e_ms": float(hr["http_e2e_ms"]) - float(sr["fn_e2e_ms"]),
                "srv_inf_minus_predict_ms": float(hr["server_inference_ms"]) - float(sr["predict_stage_ms"]),
            }
        )

    http_metrics = (
        "http_e2e_ms",
        "server_inference_ms",
        "http_minus_server_inf_ms",
        "fn_e2e_ms",
        "predict_stage_ms",
        "http_minus_fn_e2e_ms",
        "srv_inf_minus_predict_ms",
    )

    out: dict = {
        "meta_file": str(http_meta.relative_to(REPO_ROOT)),
        "csv_file": str(http_csv.relative_to(REPO_ROOT)),
        "per_cat": h_meta["per_cat"],
        "total_unique_images": h_meta["total_unique_images"],
        "repeats": h_meta["repeats"],
        "total_requests": len(h_rows),
        "started_at": h_meta["started_at"],
        "finished_at": h_meta["finished_at"],
        "wall_seconds": h_meta["wall_seconds"],
        "server_rss_snapshots_mib": h_meta["server_rss_snapshots_mib"],
        "overhead_micro_breakdown": h_meta["overhead_micro_breakdown"],
        "score_parity_vs_segmented_max_abs_diff": float(max(score_diffs)),
        "by_protocol": {},
        "ratios_fw_over_center": {},
    }

    for proto in PROTOCOLS:
        p_rows = [r for r in paired_rows if r["protocol"] == proto]
        proto_dict = {
            "overall": {m: summarize_by_repeats(p_rows, m) for m in http_metrics},
            "per_category": {},
        }
        for cat in CATEGORIES:
            c_rows = [r for r in p_rows if r["category"] == cat]
            proto_dict["per_category"][cat] = {m: summarize_by_repeats(c_rows, m) for m in http_metrics}
        out["by_protocol"][proto] = proto_dict

    def compute_http_ratios(c_dict: dict, f_dict: dict) -> dict:
        res = {}
        for metric in ("http_e2e_ms", "server_inference_ms", "fn_e2e_ms", "predict_stage_ms"):
            m_res = {}
            for stat_k in ("mean", "p50", "p95"):
                c_reps = c_dict[metric][f"{stat_k}_by_rep"]
                f_reps = f_dict[metric][f"{stat_k}_by_rep"]
                ratios = [float(fv) / float(cv) for cv, fv in zip(c_reps, f_reps, strict=True)]
                m_res[stat_k] = {
                    "median": float(np.median(ratios)),
                    "range": [float(min(ratios)), float(max(ratios))],
                    "by_rep": ratios,
                    "ratio_of_medians": float(f_dict[metric][stat_k]) / float(c_dict[metric][stat_k]),
                }
            res[metric] = m_res
        return res

    out["ratios_fw_over_center"]["overall"] = compute_http_ratios(
        out["by_protocol"]["center224"]["overall"],
        out["by_protocol"]["four_window_agg2"]["overall"],
    )
    out["ratios_fw_over_center"]["per_category"] = {
        cat: compute_http_ratios(
            out["by_protocol"]["center224"]["per_category"][cat],
            out["by_protocol"]["four_window_agg2"]["per_category"][cat],
        )
        for cat in CATEGORIES
    }
    return out


def summarize_switch_memory(raw_path: Path) -> dict:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))

    def med_range(vals: list[float]) -> dict:
        return {
            "median": float(np.median(vals)),
            "min": float(min(vals)),
            "max": float(max(vals)),
            "values": [float(x) for x in vals],
        }

    cold_by_proto: dict[str, dict] = {}
    for proto in PROTOCOLS:
        cold_by_proto[proto] = {}
        for cat in CATEGORIES:
            cb = [r for r in raw["cold_bank_runs"] if r["protocol"] == proto and r["category"] == cat]
            cf = [r for r in raw["cold_full_runs"] if r["protocol"] == proto and r["category"] == cat]
            ws = [
                rec
                for run in raw["warm_switch_runs"]
                for rec in run["records"]
                if rec["protocol"] == proto and rec["category"] == cat
            ]
            cold_by_proto[proto][cat] = {
                "bank_vectors": cb[0]["bank_vectors"],
                "bank_bytes": cb[0]["bank_bytes"],
                "bank_mib": cb[0]["bank_mib"],
                "bank_sha256": cb[0]["bank_sha256"],
                "bank_read_verify_ms": med_range([r["bank_read_verify_ms"] for r in cb]),
                "faiss_fit_ms": med_range([r["faiss_fit_ms"] for r in cb]),
                "bank_plus_faiss_ms": med_range([r["bank_plus_faiss_ms"] for r in cb]),
                "bank_only_after_bank_vmrss_mib": med_range([r["mem_after_bank"]["vmrss_mib"] for r in cb]),
                "bank_only_after_faiss_vmrss_mib": med_range([r["mem_after_faiss"]["vmrss_mib"] for r in cb]),
                "bank_only_after_faiss_vmhwm_mib": med_range([r["mem_after_faiss"]["vmhwm_mib"] for r in cb]),
                "bank_only_after_faiss_ru_maxrss_mib": med_range([r["mem_after_faiss"]["ru_maxrss_mib"] for r in cb]),
                "full_cold_init_ms": med_range([r["full_cold_init_ms"] for r in cf]),
                "full_init_vmrss_mib": med_range([r["mem_after_init"]["vmrss_mib"] for r in cf]),
                "full_init_vmhwm_mib": med_range([r["mem_after_init"]["vmhwm_mib"] for r in cf]),
                "full_infer_vmrss_mib": med_range([r["mem_after_infer"]["vmrss_mib"] for r in cf]),
                "full_infer_vmhwm_mib": med_range([r["mem_after_infer"]["vmhwm_mib"] for r in cf]),
                "full_infer_ru_maxrss_mib": med_range([r["mem_after_infer"]["ru_maxrss_mib"] for r in cf]),
                "warm_switch_load_ms": med_range([r["switch_load_ms"] for r in ws]),
                "warm_switch_vmrss_mib": med_range([r["vmrss_mib"] for r in ws]),
                "warm_switch_vmhwm_mib": med_range([r["vmhwm_mib"] for r in ws]),
            }

    all10_runs = raw["all10_runs"]
    total_bank_mib = sum(cold_by_proto[p][c]["bank_mib"] for p in PROTOCOLS for c in CATEGORIES)
    mem_total_mib = raw["machine_memory"]["memtotal_mib"]

    all10_summary = {
        "total_banks": 10,
        "total_raw_bank_mib": round(total_bank_mib, 3),
        "total_load_ms": med_range([r["total_load_ms"] for r in all10_runs]),
        "after_load_vmrss_mib": med_range([r["mem_after_all10_load"]["vmrss_mib"] for r in all10_runs]),
        "after_load_vmhwm_mib": med_range([r["mem_after_all10_load"]["vmhwm_mib"] for r in all10_runs]),
        "after_load_ru_maxrss_mib": med_range([r["mem_after_all10_load"]["ru_maxrss_mib"] for r in all10_runs]),
        "after_infer_vmrss_mib": med_range([r["mem_after_all10_infer"]["vmrss_mib"] for r in all10_runs]),
        "after_infer_vmhwm_mib": med_range([r["mem_after_all10_infer"]["vmhwm_mib"] for r in all10_runs]),
        "after_infer_ru_maxrss_mib": med_range([r["mem_after_all10_infer"]["ru_maxrss_mib"] for r in all10_runs]),
        "peak_pct_of_machine_ram": round(
            float(np.median([r["mem_after_all10_infer"]["vmhwm_mib"] for r in all10_runs])) / mem_total_mib * 100.0, 2
        ),
        "per_step_median": [],
    }
    for step_idx in range(10):
        step_recs = [r["steps"][step_idx] for r in all10_runs]
        all10_summary["per_step_median"].append(
            {
                "step": step_idx + 1,
                "protocol": step_recs[0]["protocol"],
                "category": step_recs[0]["category"],
                "bank_mib": step_recs[0]["bank_mib"],
                "load_ms_median": float(np.median([s["load_ms"] for s in step_recs])),
                "vmrss_mib_median": float(np.median([s["vmrss_mib"] for s in step_recs])),
                "vmhwm_mib_median": float(np.median([s["vmhwm_mib"] for s in step_recs])),
            }
        )

    warm_switch_overall = {
        "mem_after_warm_ort_vmrss_mib": med_range([r["mem_after_warm_ort"]["vmrss_mib"] for r in raw["warm_switch_runs"]]),
        "mem_final_vmrss_mib": med_range([r["mem_final"]["vmrss_mib"] for r in raw["warm_switch_runs"]]),
        "mem_final_vmhwm_mib": med_range([r["mem_final"]["vmhwm_mib"] for r in raw["warm_switch_runs"]]),
        "mem_final_ru_maxrss_mib": med_range([r["mem_final"]["ru_maxrss_mib"] for r in raw["warm_switch_runs"]]),
    }

    return {
        "raw_file": str(raw_path.relative_to(REPO_ROOT)),
        "repeats": raw["repeats"],
        "machine_memory": raw["machine_memory"],
        "started_at": raw["started_at"],
        "finished_at": raw["finished_at"],
        "wall_seconds": raw["wall_seconds"],
        "by_protocol_and_category": cold_by_proto,
        "warm_switch_overall": warm_switch_overall,
        "all10_resident": all10_summary,
    }


def enrich_cpu_info(sys_info: dict) -> dict:
    info = dict(sys_info)
    try:
        env = dict(os.environ)
        env["LC_ALL"] = "C"
        out = subprocess.check_output(["lscpu"], text=True, stderr=subprocess.DEVNULL, env=env)
        cores_per_socket = None
        sockets = None
        for line in out.splitlines():
            if ":" not in line:
                continue
            k, v = [x.strip() for x in line.split(":", 1)]
            if k == "Model name":
                info["cpu_model"] = v
            elif k == "Core(s) per socket":
                cores_per_socket = int(v)
            elif k == "Socket(s)":
                sockets = int(v)
            elif k == "CPU max MHz":
                info["cpu_max_mhz"] = float(v)
            elif k == "CPU min MHz":
                info["cpu_min_mhz"] = float(v)
        if cores_per_socket and sockets:
            info["physical_cores"] = cores_per_socket * sockets
    except Exception:
        pass
    return info


def main() -> int:
    holdout_meta = json.loads((OUT_DIR / "holdout421_segmented_meta.json").read_text(encoding="utf-8"))
    summary = {
        "schema": "exp12-e7-summary-stats-v1",
        "generated_at": now_iso(),
        "system_info": enrich_cpu_info(holdout_meta["system_info"]),
        "bank_sha256_verified": holdout_meta["bank_sha256_verified"],
        "parity_checks_holdout421": holdout_meta["parity_checks"],
        "holdout421_segmented": summarize_segmented_dataset(
            OUT_DIR / "holdout421_segmented_raw.csv",
            OUT_DIR / "holdout421_segmented_meta.json",
        ),
        "dev182_segmented": summarize_segmented_dataset(
            OUT_DIR / "dev182_segmented_raw.csv",
            OUT_DIR / "dev182_segmented_meta.json",
        ),
        "http_e2e_sub150": summarize_http_and_paired(
            OUT_DIR / "http_e2e_raw.csv",
            OUT_DIR / "http_e2e_meta.json",
            OUT_DIR / "holdout421_segmented_raw.csv",
        ),
        "switch_memory": summarize_switch_memory(OUT_DIR / "switch_memory_raw.json"),
        "historical_table5_5_reference": {
            "source": "experiments/论文补强实验_20261204/data/exp1_online_dual_mode_http.json (ONNX CPU, M0, n=15 = 5 cats x 1 img x 3 repeats)",
            "center224_inference_mean_ms": 403.19,
            "center224_inference_p95_ms": 488.97,
            "center224_http_e2e_mean_ms": 686.09,
            "center224_http_e2e_p95_ms": 832.76,
            "four_window_inference_mean_ms": 1651.84,
            "four_window_inference_p95_ms": 1949.34,
            "four_window_http_e2e_mean_ms": 1944.63,
            "four_window_http_e2e_p95_ms": 2135.53,
            "ratio_predict_mean": 4.0969,
            "ratio_http_e2e_mean": 2.8344,
        },
    }

    out_path = OUT_DIR / "summary_stats.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print key headline tables for inspection
    h_seg = summary["holdout421_segmented"]
    d_seg = summary["dev182_segmented"]
    http = summary["http_e2e_sub150"]
    sw = summary["switch_memory"]

    print("=== HOLDOUT 421 OVERALL (median of 3 repeats, n=421) ===")
    for p in PROTOCOLS:
        ov = h_seg["by_protocol"][p]["overall"]
        print(f"  [{p}]")
        for m in ("preprocess_ms", "io_decode_ms", "resize_norm_ms", "backbone_ms", "ort_forward_ms", "patch_embed_ms",
                  "scoring_ms", "faiss_nn_ms", "seg_smooth_ms", "aggregation_ms", "decision_ms", "fn_e2e_ms", "predict_stage_ms", "residual_ms"):
            s = ov[m]
            print(f"    {m:18s}: mean={s['mean']:7.2f} {tuple(round(x,2) for x in s['mean_rep_range'])} | p50={s['p50']:7.2f} | p95={s['p95']:7.2f} | p99={s['p99']:7.2f} | std={s['std']:6.2f}")

    print("\n=== RATIOS FW / CENTER ===")
    for name, src, metrics in (
        ("holdout421_segmented", h_seg["ratios_fw_over_center"]["overall"], ("predict_stage_ms", "model_core_ms", "fn_e2e_ms")),
        ("dev182_segmented", d_seg["ratios_fw_over_center"]["overall"], ("predict_stage_ms", "model_core_ms", "fn_e2e_ms")),
        ("http_e2e_sub150", http["ratios_fw_over_center"]["overall"], ("server_inference_ms", "http_e2e_ms", "predict_stage_ms", "fn_e2e_ms")),
    ):
        print(f"  [{name}]")
        for m in metrics:
            rm = src[m]["mean"]
            rp50 = src[m]["p50"]
            rp95 = src[m]["p95"]
            print(f"    {m:20s}: mean={rm['median']:.3f}x [{rm['range'][0]:.3f}, {rm['range'][1]:.3f}] | p50={rp50['median']:.3f}x | p95={rp95['median']:.3f}x")

    print("\n=== HTTP E2E vs FN E2E (n=150, 30/cat x 3 repeats) ===")
    print(f"  score parity max_abs_diff = {http['score_parity_vs_segmented_max_abs_diff']:.3e}")
    for p in PROTOCOLS:
        ov = http["by_protocol"][p]["overall"]
        print(f"  [{p}] http_e2e mean={ov['http_e2e_ms']['mean']:.2f} (p50={ov['http_e2e_ms']['p50']:.2f}, p95={ov['http_e2e_ms']['p95']:.2f}, p99={ov['http_e2e_ms']['p99']:.2f}) | "
              f"srv_inf mean={ov['server_inference_ms']['mean']:.2f} | fn_e2e(same150) mean={ov['fn_e2e_ms']['mean']:.2f} | "
              f"http-fn_e2e mean={ov['http_minus_fn_e2e_ms']['mean']:.2f} (p50={ov['http_minus_fn_e2e_ms']['p50']:.2f}) | "
              f"http-srv_inf mean={ov['http_minus_server_inf_ms']['mean']:.2f} | srv_inf-pred mean={ov['srv_inf_minus_predict_ms']['mean']:.2f}")
    print("  overhead_micro_breakdown:", json.dumps(http["overhead_micro_breakdown"]))

    print("\n=== SWITCH & MEMORY ===")
    print(f"  Machine MemTotal: {sw['machine_memory']['memtotal_mib']} MiB ({sw['machine_memory']['memtotal_gib']} GiB)")
    print(f"  All 10 resident: total_load={sw['all10_resident']['total_load_ms']['median']:.1f} ms, "
          f"after_infer RSS={sw['all10_resident']['after_infer_vmrss_mib']['median']:.1f} MiB, "
          f"VmHWM={sw['all10_resident']['after_infer_vmhwm_mib']['median']:.1f} MiB ({sw['all10_resident']['peak_pct_of_machine_ram']}% of RAM)")
    print(f"Wrote -> {out_path.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
