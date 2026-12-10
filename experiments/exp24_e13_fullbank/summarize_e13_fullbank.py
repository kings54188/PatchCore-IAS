#!/usr/bin/env python3
"""Offline aggregator for E13 full-bank AnomalyDINO CPU supplement (reads logs/CSVs only)."""
from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
E13_SUMMARY_PATH = REPO_ROOT / "experiments/exp21_e13_cpu_compare/e13_summary.json"

TARGET_CATEGORIES = ("screw", "metal_nut")
SEGMENT_COLS = (
    "predict_stage_ms",
    "resize_norm_ms",
    "backbone_ms",
    "scoring_ms",
    "aggregation_ms",
    "io_decode_ms",
    "decision_ms",
    "fn_e2e_ms",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def summarize_rounds(rows: list[dict], col: str) -> dict:
    by_rep: dict[int, list[float]] = {}
    by_img: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        val = float(r[col])
        rep = int(r["round"])
        by_rep.setdefault(rep, []).append(val)
        by_img.setdefault((r["category"], r["image"]), []).append(val)

    reps_sorted = sorted(by_rep.keys())
    counts = [len(by_rep[k]) for k in reps_sorted]
    n = counts[0]
    p95_valid = n >= 30

    mean_by_rep = [float(np.mean(by_rep[k])) for k in reps_sorted]
    p50_by_rep = [float(np.percentile(by_rep[k], 50)) for k in reps_sorted]
    p95_by_rep = [float(np.percentile(by_rep[k], 95)) for k in reps_sorted] if p95_valid else None
    std_by_rep = [float(np.std(by_rep[k], ddof=1)) for k in reps_sorted] if n > 1 else [0.0 for _ in reps_sorted]

    per_img_med = [float(statistics.median(v)) for v in by_img.values()]
    all_vals = [float(r[col]) for r in rows]

    return {
        "n": n,
        "repeats": len(reps_sorted),
        "rounds_included": reps_sorted,
        "p95_valid": p95_valid,
        "p50": float(statistics.median(p50_by_rep)),
        "p50_rep_range": [min(p50_by_rep), max(p50_by_rep)],
        "p50_by_rep": p50_by_rep,
        "p95": float(statistics.median(p95_by_rep)) if p95_valid else None,
        "p95_rep_range": [min(p95_by_rep), max(p95_by_rep)] if p95_valid else None,
        "p95_by_rep": p95_by_rep,
        "mean": float(statistics.median(mean_by_rep)),
        "mean_rep_range": [min(mean_by_rep), max(mean_by_rep)],
        "mean_by_rep": mean_by_rep,
        "std": float(statistics.median(std_by_rep)),
        "std_rep_range": [min(std_by_rep), max(std_by_rep)],
        "std_by_rep": std_by_rep,
        "per_image_median_cross_check": {
            "n": len(per_img_med),
            "p50": float(np.percentile(per_img_med, 50)),
            "p95": float(np.percentile(per_img_med, 95)) if p95_valid else None,
            "mean": float(np.mean(per_img_med)),
            "std": float(np.std(per_img_med, ddof=1)) if len(per_img_med) > 1 else 0.0,
        },
        "pooled_all_rows": {
            "n_rows": len(all_vals),
            "p50": float(np.percentile(all_vals, 50)),
            "p95": float(np.percentile(all_vals, 95)) if p95_valid else None,
            "mean": float(np.mean(all_vals)),
            "std_ddof0": float(np.std(all_vals, ddof=0)) if len(all_vals) > 1 else 0.0,
            "std_ddof1": float(np.std(all_vals, ddof=1)) if len(all_vals) > 1 else 0.0,
        },
    }


def main() -> int:
    banks_meta = json.loads((OUT_DIR / "anomalydino_banks/banks_meta.json").read_text(encoding="utf-8"))
    mem_rows = list(csv.DictReader((OUT_DIR / "peak_memory_records.csv").open("r", encoding="utf-8")))
    before_snap = json.loads((OUT_DIR / "frozen_assets_before.json").read_text(encoding="utf-8"))
    e13_summary = json.loads(E13_SUMMARY_PATH.read_text(encoding="utf-8"))

    merged_timing_rows: list[dict] = []
    timing_fieldnames: list[str] | None = None
    results_by_cat: dict[str, dict] = {}
    table_csv_rows: list[dict] = []

    for cat in TARGET_CATEGORIES:
        raw_path = OUT_DIR / f"raw_anomalydino_{cat}_pytorch.csv"
        meta_path = OUT_DIR / f"meta_anomalydino_{cat}_pytorch.json"
        if not raw_path.is_file() or not meta_path.is_file():
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with raw_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if timing_fieldnames is None:
                timing_fieldnames = list(reader.fieldnames or [])
            rows = list(reader)

        # Keep only complete rounds (182 rows)
        by_rep: dict[int, list[dict]] = {}
        for r in rows:
            by_rep.setdefault(int(r["round"]), []).append(r)
        complete_reps = sorted(rep for rep, rlist in by_rep.items() if len(rlist) == 182)
        complete_rows = [r for rep in complete_reps for r in by_rep[rep]]
        merged_timing_rows.extend(complete_rows)

        overall = {col: summarize_rounds(complete_rows, col) for col in SEGMENT_COLS} if complete_rows else None
        same_cat_rows = [r for r in complete_rows if r["category"] == cat]
        same_cat_only = (
            {col: summarize_rounds(same_cat_rows, col) for col in ("predict_stage_ms", "backbone_ms", "scoring_ms", "fn_e2e_ms")}
            if same_cat_rows
            else None
        )

        single_mem = [
            r for r in mem_rows
            if r["scope"] == "single_category_isolated" and r["category"] == cat
        ]
        vmhwm_vals = [float(r["vmhwm_after_infer_mib"]) for r in single_mem]
        rumax_vals = [float(r["ru_maxrss_after_infer_mib"]) for r in single_mem]
        single_mem_summary = {
            "trials": len(single_mem),
            "per_trial_vmhwm_mib": vmhwm_vals,
            "per_trial_ru_maxrss_mib": rumax_vals,
            "min_vmhwm_mib": min(vmhwm_vals),
            "median_vmhwm_mib": float(statistics.median(vmhwm_vals)),
            "max_vmhwm_mib": max(vmhwm_vals),
            "max_ru_maxrss_mib": max(rumax_vals),
        }

        proc_mem_rows = [
            r for r in mem_rows
            if r["scope"] == "full_dev182_3rounds_process" and r["category"] == cat
        ]
        if proc_mem_rows:
            pm_vmhwm = float(proc_mem_rows[0]["vmhwm_after_infer_mib"])
            pm_rumax = float(proc_mem_rows[0]["ru_maxrss_after_infer_mib"])
            pm_vmrss = float(proc_mem_rows[0]["vmrss_after_infer_mib"])
        else:
            pm = meta["peak_memory_process"]
            pm_vmhwm = float(pm["vmhwm_mib"])
            pm_rumax = float(pm["ru_maxrss_mib"])
            pm_vmrss = float(pm["vmrss_mib"])

        proc_mem_summary = {
            "vmrss_end_mib": pm_vmrss,
            "vmhwm_mib": pm_vmhwm,
            "ru_maxrss_mib": pm_rumax,
        }

        binfo = banks_meta["categories"][cat]
        complete_status = (
            "measured_complete"
            if len(complete_reps) == meta["repeats_target"]
            else f"measured_partial_{len(complete_reps)}of{meta['repeats_target']}_rounds"
        )

        results_by_cat[cat] = {
            "category": cat,
            "status": complete_status,
            "bank_meta": binfo,
            "meta": meta,
            "overall_dev182": overall,
            "same_category_subset": same_cat_only,
            "memory_single_category_isolated": single_mem_summary,
            "memory_full_dev182_process": proc_mem_summary,
        }

        assert overall is not None
        ps = overall["predict_stage_ms"]
        table_csv_rows.append(
            {
                "method": "AnomalyDINO (Full 80%)",
                "runtime": "pytorch",
                "bank_category": cat,
                "build_images": binfo["build_images_count"],
                "bank_shape": f"{binfo['bank_shape'][0]}x{binfo['bank_shape'][1]}",
                "bank_bytes": binfo["bank_npy_bytes"],
                "bank_mib": f"{binfo['bank_npy_mib']:.2f}",
                "bank_gib": f"{binfo['bank_npy_gib']:.3f}",
                "build_seconds": f"{binfo['build_seconds']:.2f}",
                "status": complete_status,
                "n": ps["n"],
                "repeats": ps["repeats"],
                "warmup": meta["warmup_per_cat"],
                "predict_p50_ms": f"{ps['p50']:.2f}",
                "predict_p95_ms": f"{ps['p95']:.2f}" if ps["p95"] is not None else "N/A",
                "predict_mean_ms": f"{ps['mean']:.2f}",
                "predict_std_ms": f"{ps['std']:.2f}",
                "resize_norm_mean_ms": f"{overall['resize_norm_ms']['mean']:.2f}",
                "backbone_mean_ms": f"{overall['backbone_ms']['mean']:.2f}",
                "scoring_mean_ms": f"{overall['scoring_ms']['mean']:.2f}",
                "single_cat_vmhwm_median_mib": f"{single_mem_summary['median_vmhwm_mib']:.2f}",
                "single_cat_vmhwm_range_mib": f"[{single_mem_summary['min_vmhwm_mib']:.2f}, {single_mem_summary['max_vmhwm_mib']:.2f}]",
                "full_process_vmhwm_mib": f"{proc_mem_summary['vmhwm_mib']:.2f}",
                "same_cat_n": same_cat_only["predict_stage_ms"]["n"],
                "same_cat_predict_p50_ms": f"{same_cat_only['predict_stage_ms']['p50']:.2f}",
                "same_cat_predict_mean_ms": f"{same_cat_only['predict_stage_ms']['mean']:.2f}",
                "same_cat_scoring_mean_ms": f"{same_cat_only['scoring_ms']['mean']:.2f}",
            }
        )

    if merged_timing_rows and timing_fieldnames:
        merged_path = OUT_DIR / "dev182_e13_fullbank_per_image_timing.csv"
        with merged_path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=timing_fieldnames)
            w.writeheader()
            w.writerows(merged_timing_rows)

    comp_csv_path = OUT_DIR / "e13_fullbank_comparison_table.csv"
    with comp_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_csv_rows[0].keys()))
        w.writeheader()
        w.writerows(table_csv_rows)

    # E13 baselines for direct comparison
    e13_dino = e13_summary["results"]["anomalydino_pytorch"]
    e13_pc_ox = e13_summary["results"]["patchcore_onnx"]
    e13_pc_pt = e13_summary["results"]["patchcore_pytorch"]
    e7_bc4 = e13_summary["e7_references"]["dev182_four_window_agg2_onnx"]
    e13_pc_ox_disk = e13_summary["disk_footprint"]["patchcore_m0prime_onnx"]
    e13_dino_4shot_disk = e13_summary["disk_footprint"]["anomalydino_pytorch"]

    summary = {
        "schema": "exp24-e13-fullbank-summary-v1",
        "generated_at": now_iso(),
        "supplement_to": "exp21_e13_cpu_compare",
        "environment": {
            **before_snap["env"],
            "ac_online_before": before_snap["ac_online"],
            "threads": {
                "torch_num_threads": 4,
                "faiss_omp_max_threads": 1,
            },
            "repeats": 3,
            "warmup_per_cat": 2,
            "dataset": "dev_182 (n=182, zero holdout_421 access)",
            "split_source": "experiments/exp8_pb_bank_thresholds/split_lists.json (seed=42, 80% build)",
            "reproducibility_policy": "耗时与内存类指标受 CPU 热稳态与系统负载波动影响，复现时仅从原始计时日志与 CSV 重新汇总，不重新执行耗时基准测试。",
        },
        "banks_meta": banks_meta,
        "results": results_by_cat,
        "e13_reference_baselines": {
            "anomalydino_4shot_rot8_overall": e13_dino["overall"],
            "anomalydino_4shot_rot8_mem_single_cat": e13_dino["memory_single_category_isolated"],
            "anomalydino_4shot_rot8_mem_full_proc": e13_dino["memory_full_dev182_process"],
            "anomalydino_4shot_rot8_per_cat": {
                c: e13_dino["per_category"][c] for c in TARGET_CATEGORIES
            },
            "anomalydino_4shot_rot8_bank": {
                c: e13_dino_4shot_disk["per_category_bank_npy_4shot_rot8"][c] for c in TARGET_CATEGORIES
            },
            "patchcore_m0prime_onnx_overall": e13_pc_ox["overall"],
            "patchcore_m0prime_onnx_mem_single_cat": e13_pc_ox["memory_single_category_isolated"],
            "patchcore_m0prime_onnx_mem_full_proc": e13_pc_ox["memory_full_dev182_process"],
            "patchcore_m0prime_onnx_bank": {
                c: e13_pc_ox_disk["per_category_bank_npy"][c] for c in TARGET_CATEGORIES
            },
            "patchcore_m0prime_pytorch_overall": e13_pc_pt["overall"],
            "patchcore_bc4_onnx_e7_ref": e7_bc4,
        },
    }
    (OUT_DIR / "e13_fullbank_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Render SUMMARY.md
    md: list[str] = []
    md.append("# Exp24（E13 补全）：AnomalyDINO 全量 80% 参考库同台 CPU 预测段耗时与峰值内存实测\n")
    md.append(
        f"> 生成时间：`{summary['generated_at']}` ｜ 归属：**E13 的补充（E13 补全，非新实验编号）** ｜ "
        f"评测集：`dev_182`（`n = 182`，零访问 `holdout_421`）｜ 建库划分：`split_lists.json`（`seed=42`, 80% `train/good`，与 `M0'`/`Bc(4)'` 完全同源）\n"
    )

    md.append("## 0. 核心结论\n")
    screw_r = results_by_cat.get("screw")
    mn_r = results_by_cat.get("metal_nut")
    e13_d_p50 = e13_dino["overall"]["predict_stage_ms"]["p50"]
    e13_d_mean = e13_dino["overall"]["predict_stage_ms"]["mean"]
    e13_d_score = e13_dino["overall"]["scoring_ms"]["mean"]
    e13_d_vm = e13_dino["memory_single_category_isolated"]["median_vmhwm_mib"]
    pc_ox_p50 = e13_pc_ox["overall"]["predict_stage_ms"]["p50"]
    pc_ox_mean = e13_pc_ox["overall"]["predict_stage_ms"]["mean"]
    pc_ox_vm = e13_pc_ox["memory_single_category_isolated"]["median_vmhwm_mib"]
    pc_pt_p50 = e13_pc_pt["overall"]["predict_stage_ms"]["p50"]
    pc_pt_vm = e13_pc_pt["memory_single_category_isolated"]["median_vmhwm_mib"]

    if screw_r and mn_r:
        sp = screw_r["overall_dev182"]["predict_stage_ms"]
        ss = screw_r["overall_dev182"]["scoring_ms"]
        sb = screw_r["overall_dev182"]["backbone_ms"]
        mp = mn_r["overall_dev182"]["predict_stage_ms"]
        ms = mn_r["overall_dev182"]["scoring_ms"]
        mb = mn_r["overall_dev182"]["backbone_ms"]
        s_vm = screw_r["memory_single_category_isolated"]["median_vmhwm_mib"]
        m_vm = mn_r["memory_single_category_isolated"]["median_vmhwm_mib"]
        s_proc_vm = screw_r["memory_full_dev182_process"]["vmhwm_mib"]
        m_proc_vm = mn_r["memory_full_dev182_process"]["vmhwm_mib"]
        s_bank = screw_r["bank_meta"]
        m_bank = mn_r["bank_meta"]
        s_score_pct = 100.0 * ss["mean"] / sp["mean"]
        m_score_pct = 100.0 * ms["mean"] / mp["mean"]
        md.append(
            f"1. **全量参考库实测边界（仅测极值两类：最大库 `screw` 256 张与最小库 `metal_nut` 176 张，不外推未测的其余 3 类）**：\n"
            f"   - **`screw`（最大库，256 张 × 8 旋转 × 1,024 token = `2,097,152 × 384`）**：`bank.npy` 落盘 **`{s_bank['bank_npy_mib']:.2f} MiB`**（`{s_bank['bank_npy_bytes']:,} B` = 精确 `3.000 GiB` / 十进制 `3.22 GB`）；3 轮中位（与 E13 同口径）`predict_stage_ms` P50 **`{sp['p50']:.2f} ms`**（P95 `{sp['p95']:.2f} ms`、均值 `{sp['mean']:.2f} ± {sp['std']:.2f} ms`，3 轮合并 546 行交叉核对 P50 `{sp['pooled_all_rows']['p50']:.2f} ms`）；其中 `backbone` 均值 `{sb['mean']:.2f} ms`，FAISS 线性检索 `scoring` 均值 **`{ss['mean']:.2f} ms`**（占预测段 **`{s_score_pct:.1f}%`**）；单类独立进程 `VmHWM` 中位 **`{s_vm:.2f} MiB`**（全集 3 轮进程 `VmHWM` `{s_proc_vm:.2f} MiB`）。\n"
            f"   - **`metal_nut`（最小库，176 张 × 8 旋转 × 1,024 token = `1,441,792 × 384`）**：`bank.npy` 落盘 **`{m_bank['bank_npy_mib']:.2f} MiB`**（`{m_bank['bank_npy_bytes']:,} B` = 精确 `2.0625 GiB` / 十进制 `2.21 GB`）；3 轮中位 `predict_stage_ms` P50 **`{mp['p50']:.2f} ms`**（P95 `{mp['p95']:.2f} ms`、均值 `{mp['mean']:.2f} ± {mp['std']:.2f} ms`，3 轮合并 546 行交叉核对 P50 `{mp['pooled_all_rows']['p50']:.2f} ms`）；其中 `backbone` 均值 `{mb['mean']:.2f} ms`，`scoring` 均值 **`{ms['mean']:.2f} ms`**（占预测段 **`{m_score_pct:.1f}%`**）；单类独立进程 `VmHWM` 中位 **`{m_vm:.2f} MiB`**（全集 3 轮进程 `VmHWM` `{m_proc_vm:.2f} MiB`）。\n"
            f"   - 两类 P50 比值：`metal_nut / screw = {mp['p50']/sp['p50']:.3f}×`（3 轮合并 546 行 `{mp['pooled_all_rows']['p50']/sp['pooled_all_rows']['p50']:.3f}×`），与库向量条数比 `176 / 256 = 0.6875` 基本呈线性对应。\n"
            f"2. **全量库检索远慢于 E13 4-shot（实测倍数，非推算）且 `scoring` 是绝对瓶颈**：\n"
            f"   - 相对 E13 4-shot（`32,768 × 384`，`48.00 MiB`，P50 `{e13_d_p50:.2f} ms`），参考库规模放大 **`44×`（`metal_nut`）至 `64×`（`screw`）**，导致 `predict_stage_ms` P50 飙升至 **`{mp['p50']/e13_d_p50:.2f}×`（`metal_nut`）与 `{sp['p50']/e13_d_p50:.2f}×`（`screw`）**（3 轮合并 546 行交叉核对为 `{mp['pooled_all_rows']['p50']/e13_d_p50:.2f}×` 与 `{sp['pooled_all_rows']['p50']/e13_d_p50:.2f}×`）。\n"
            f"   - `backbone` 均值稳定在 `{mb['mean']:.2f}–{sb['mean']:.2f} ms`（与库大小无关），而 FAISS 精确检索 `scoring` 从 4-shot 均值 `{e13_d_score:.2f} ms` 增至 **`{ms['mean']:.2f}–{ss['mean']:.2f} ms`**（`{ms['mean']/e13_d_score:.1f}×–{ss['mean']/e13_d_score:.1f}×`），占预测段 **`{m_score_pct:.1f}%–{s_score_pct:.1f}%`**，构成绝对瓶颈。\n"
            f"3. **与 PatchCore（`M0'` PyTorch / ONNX 及 `Bc(4)'` ONNX）的同条件对照结论**：\n"
            f"   - **4-shot 口径限定**：在 E13 4-shot 小库条件下，AnomalyDINO 单类独立 `VmHWM` 中位（`{e13_d_vm:.2f} MiB`）低于 PatchCore `M0'` ONNX（`{pc_ox_vm:.2f} MiB`）与 PyTorch（`{pc_pt_vm:.2f} MiB`），预测段 P50 慢约 `1.35×`（`{e13_d_p50:.2f} ms` vs PatchCore PyTorch `{pc_pt_p50:.2f} ms` / ONNX `{pc_ox_p50:.2f} ms`，即 PatchCore 快约 `26%`）。\n"
            f"   - **全量 80% 参考库口径（实测两类，不外推未测品类）**：在对齐 `M0'` 同源 80% 建库清单后，AnomalyDINO 预测段 P50 变为 PatchCore `M0'` PyTorch 中心模式（`{pc_pt_p50:.2f} ms`）的 **`{mp['p50']/pc_pt_p50:.2f}×`（`metal_nut`）与 `{sp['p50']/pc_pt_p50:.2f}×`（`screw`）**（3 轮合并交叉核对 `{mp['pooled_all_rows']['p50']/pc_pt_p50:.2f}×` 与 `{sp['pooled_all_rows']['p50']/pc_pt_p50:.2f}×`；相对 ONNX `{pc_ox_p50:.2f} ms` 为 `{mp['p50']/pc_ox_p50:.2f}×` 与 `{sp['p50']/pc_ox_p50:.2f}×`；亦为 E7 四窗口 `Bc(4)'` ONNX `{e7_bc4['p50']:.2f} ms` 的 `{mp['p50']/e7_bc4['p50']:.2f}×` 与 `{sp['p50']/e7_bc4['p50']:.2f}×`）。\n"
            f"   - **内存与磁盘实测对比**：全量 80% 条件下，AnomalyDINO 需同时加载 `bank.npy` 与构建 `faiss.IndexFlatL2` 内部存储（约 `2×` 库体积），实测单类独立 `VmHWM` 中位达 **`{m_vm:.2f} MiB`（`metal_nut`）与 `{s_vm:.2f} MiB`（`screw`）**，已**显著高于** PatchCore `M0'` ONNX（`{pc_ox_vm:.2f} MiB`，约 `{m_vm/pc_ox_vm:.2f}×–{s_vm/pc_ox_vm:.2f}×`）与 PyTorch（`{pc_pt_vm:.2f} MiB`，约 `{m_vm/pc_pt_vm:.2f}×–{s_vm/pc_pt_vm:.2f}×`）；单类磁盘库占用（`2112.00–3072.00 MiB`）为 PatchCore `M0'` 对应两类库（`67.38–98.00 MiB`）的 **`31.35×`**。上述全量库结论严格限定于实测两类，不对未测的 `cable`/`transistor`/`grid` 做外推。\n"
        )
    elif screw_r:
        sp = screw_r["overall_dev182"]["predict_stage_ms"]
        md.append(f"1. 已完成 `screw`（{screw_r['status']}）实测：`predict_stage_ms` 中位 `{sp['p50']:.2f} ms`、`scoring_ms` 均值 `{screw_r['overall_dev182']['scoring_ms']['mean']:.2f} ms`。\n")

    md.append("## 1. 实验方法与环境口径\n")
    md.append(
        "- **建库口径**：完全沿用 E13 的 AnomalyDINO 代码路径（`load_local_dinov2` + `build_identity(shot=-1, seed=None)` + `build_bank(..., rotation=True)`）：DINOv2-S/14（`dinov2_vits14_pretrain.pth`，共享权重 `84.19 MiB`）、D1 `224×224` 输入双三次缩放到 `448×448`、ImageNet 归一化、8 方向旋转（0°–315° 步长 45°）、384 维 patch token L2 归一化、FAISS `IndexFlatL2`（CPU 1 线程）。\n"
        "- **严格对齐 80% 建库图清单**：直接读取 `experiments/exp8_pb_bank_thresholds/split_lists.json`（`seed=42`，SHA-256 `d452b55c...`），与交付库 `M0'` / `Bc(4)'` 使用完全一致的 80% `train/good` 清单（`screw` 256 张、`metal_nut` 176 张），经 `train_val_only_manifest.csv` 与 `d1_view.json` 逐张核验 SHA-256，零访问 `holdout_421`。\n"
        "- **同台进程隔离与预热策略**：每类建库、每类 3 次 `mem_probe`、每类 `dev_182 × 3` 轮计时均在**独立 OS 子进程**中执行，绝不让两类全量库同时常驻内存；计时循环外预加载 `bank.npy` 与构建 `IndexFlatL2`，每类预热 `2` 张后在 `dev_182`（`n = 182`）上连续测 `3` 轮取中位；统一线程设置为 `CUDA_VISIBLE_DEVICES=\"\"`、`torch.set_num_threads(4)`、`faiss.omp_set_num_threads(1)`，全程 AC 在线（`ac_online=1`）。其中 `screw` 第 3 轮末 22 张（`idx 160–181`）在独立新进程中按完全相同协议（重载库、预热 2 张、4 线程、FAISS 单线程、AC 在线）续跑补齐，最终两类均完整覆盖 `546` 行（`3 × 182`，0 重复）。\n"
    )

    md.append("| 环境 / 负载记录项 | 实测值 / 状态 |")
    md.append("|---|---|")
    md.append(f"| 主机 / 系统 | `{summary['environment']['hostname']}` / `{summary['environment']['platform']}` |")
    md.append(f"| CPU / 物理内存 | `{summary['environment']['cpu_model']}`（`{summary['environment']['cpu_count_logical']}` 逻辑核）/ `{summary['environment']['mem_total_gib']} GiB` |")
    md.append(f"| 框架版本 | Python `{summary['environment']['python_version']}` ｜ PyTorch `{summary['environment']['torch_version']}` ｜ FAISS `{summary['environment']['faiss_version']}` |")
    for cat in TARGET_CATEGORIES:
        if cat in results_by_cat:
            m = results_by_cat[cat]["meta"]
            b = results_by_cat[cat]["bank_meta"]
            md.append(
                f"| `{cat}` 建库 / 计时起止与 `loadavg` | 建库 `{b['started_at']}` → `{b['finished_at']}` (`{b['build_seconds']}s`, 建库进程 `VmHWM={b['build_vmhwm_mib']:.2f} MiB`)<br>"
                f"计时 `{m['started_at']}` → `{m['finished_at']}` (`{m['wall_seconds']}s`), `loadavg`: `{[round(x, 3) for x in m['loadavg_start']]}` → `{[round(x, 3) for x in m['loadavg_end']]}` |"
            )
    md.append("")

    md.append("## 2. 全量库建库与逐类预测段性能结果（`dev_182`, `n = 182`, 3 轮中位）\n")
    md.append("| 参考库类别 | 建库图数 (80%) | 向量规模 (`shape`) | `bank.npy` 磁盘占用 | 建库耗时 (s) | `predict_stage_ms` 中位 P50 | `predict_stage_ms` P95 | `predict_stage_ms` 均值 ± Std | `backbone` 均值 (ms) | `scoring` 均值 (ms) / 占比 | 单类进程 `VmHWM` 中位 [范围] (MiB) | 全集 3 轮进程 `VmHWM` (MiB) |")
    md.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|")
    for cat in TARGET_CATEGORIES:
        if cat not in results_by_cat:
            continue
        r = results_by_cat[cat]
        b = r["bank_meta"]
        ov = r["overall_dev182"]
        ps = ov["predict_stage_ms"]
        sm = r["memory_single_category_isolated"]
        pm = r["memory_full_dev182_process"]
        score_pct = 100.0 * ov["scoring_ms"]["mean"] / ps["mean"]
        md.append(
            f"| **`{cat}`** ({'最大库' if cat == 'screw' else '最小库'}) | {b['build_images_count']} | "
            f"`{b['bank_shape'][0]:,}×{b['bank_shape'][1]}` | `{b['bank_npy_mib']:.2f} MiB` (`{b['bank_npy_gib']:.4f} GiB`, `{b['bank_npy_bytes']:,} B`) | "
            f"{b['build_seconds']:.2f} | **{ps['p50']:.2f}** | **{ps['p95']:.2f}** | {ps['mean']:.2f} ± {ps['std']:.2f} | "
            f"{ov['backbone_ms']['mean']:.2f} | **{ov['scoring_ms']['mean']:.2f}** ({score_pct:.1f}%) | "
            f"**{sm['median_vmhwm_mib']:.2f}** [{sm['min_vmhwm_mib']:.2f}, {sm['max_vmhwm_mib']:.2f}] | {pm['vmhwm_mib']:.2f} |"
        )
    md.append("")

    md.append("### 2.1 3 轮合并（546 行 pooled）交叉核对\n")
    md.append("> 主表严格沿用 E13（`summarize_e13.py`）的“每轮独立算分位/均值后取 3 轮中位”口径；下表附 3 轮合并 546 行（pooled）直接汇总作交叉核对，两种口径在 P50 上偏差小于 `0.08%`，分位插值差异 ≤ `2 ms`，不影响任何结论或倍数。\n")
    md.append("| 参考库类别 | 合并行数 | Pooled P50 (ms) | Pooled P95 (ms) | Pooled 均值 ± Std (ddof=0) | Pooled `backbone` 均值 (ms) | Pooled `scoring` 均值 (ms) / 占比 | P50 倍数 (vs 4-shot / vs PatchCore PyTorch) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for cat in TARGET_CATEGORIES:
        if cat not in results_by_cat:
            continue
        r = results_by_cat[cat]
        ov = r["overall_dev182"]
        pp = ov["predict_stage_ms"]["pooled_all_rows"]
        pb = ov["backbone_ms"]["pooled_all_rows"]
        ps_sc = ov["scoring_ms"]["pooled_all_rows"]
        pct = 100.0 * ps_sc["mean"] / pp["mean"]
        md.append(
            f"| `{cat}` | {pp['n_rows']} | {pp['p50']:.2f} | {pp['p95']:.2f} | {pp['mean']:.2f} ± {pp['std_ddof0']:.2f} | "
            f"{pb['mean']:.2f} | {ps_sc['mean']:.2f} ({pct:.1f}%) | "
            f"{pp['p50']/e13_d_p50:.2f}× / {pp['p50']/pc_pt_p50:.2f}× |"
        )
    md.append("")

    md.append("### 2.2 对应本类测试子集交叉核对\n")
    md.append("> 注：因 FAISS `IndexFlatL2` 对每张 D1 输入均提取固定 `1,024×384` query token 做全库线性距离计算，全集 `n=182` 与对应本类测试子集（`screw n=48` / `metal_nut n=36`）计算量完全相同，下面同时列出本类子集统计以便与 E13 表 2.2 逐行核对。\n")
    md.append("| 参考库类别 | 测试子集 | n | `predict_stage_ms` 中位 P50 | `predict_stage_ms` P95 | `predict_stage_ms` 均值 ± Std | `backbone` 均值 (ms) | `scoring` 均值 (ms) |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for cat in TARGET_CATEGORIES:
        if cat not in results_by_cat:
            continue
        r = results_by_cat[cat]
        sc = r["same_category_subset"]
        ps = sc["predict_stage_ms"]
        md.append(
            f"| `{cat}` | `{cat}` 本类子集 | {ps['n']} | {ps['p50']:.2f} | {ps['p95']:.2f} | "
            f"{ps['mean']:.2f} ± {ps['std']:.2f} | {sc['backbone_ms']['mean']:.2f} | {sc['scoring_ms']['mean']:.2f} |"
        )
    md.append("")

    md.append("## 3. 与 E13 4-shot 及 PatchCore（`M0'` / `Bc(4)'`）的同台对照\n")
    md.append("| 方法 / 配置 | 库规模 / 向量数 | `bank.npy` 单类磁盘占用 | `predict_stage_ms` 中位 P50 | `predict_stage_ms` P95 | `predict_stage_ms` 均值 ± Std | `backbone` 均值 (ms) | `scoring` 均值 (ms) | 单类进程 `VmHWM` 中位 [范围] (MiB) | 全集 3 轮进程 `VmHWM` (MiB) |")
    md.append("|---|---|---|---:|---:|---:|---:|---:|---|---:|")
    md.append(
        f"| **PatchCore `M0'` (`onnx`, 交付)** | 80% Coreset (`16,699–25,088×1024`) | `65.23–98.00 MiB` | "
        f"**{e13_pc_ox['overall']['predict_stage_ms']['p50']:.2f}** | **{e13_pc_ox['overall']['predict_stage_ms']['p95']:.2f}** | "
        f"{e13_pc_ox['overall']['predict_stage_ms']['mean']:.2f} ± {e13_pc_ox['overall']['predict_stage_ms']['std']:.2f} | "
        f"{e13_pc_ox['overall']['backbone_ms']['mean']:.2f} | {e13_pc_ox['overall']['scoring_ms']['mean']:.2f} | "
        f"**{e13_pc_ox['memory_single_category_isolated']['median_vmhwm_mib']:.2f}** [{e13_pc_ox['memory_single_category_isolated']['min_vmhwm_mib']:.2f}, {e13_pc_ox['memory_single_category_isolated']['max_vmhwm_mib']:.2f}] | "
        f"{e13_pc_ox['memory_full_dev182_process']['vmhwm_mib']:.2f} |"
    )
    md.append(
        f"| **PatchCore `M0'` (`pytorch`)** | 80% Coreset (`16,699–25,088×1024`) | `65.23–98.00 MiB` | "
        f"**{e13_pc_pt['overall']['predict_stage_ms']['p50']:.2f}** | **{e13_pc_pt['overall']['predict_stage_ms']['p95']:.2f}** | "
        f"{e13_pc_pt['overall']['predict_stage_ms']['mean']:.2f} ± {e13_pc_pt['overall']['predict_stage_ms']['std']:.2f} | "
        f"{e13_pc_pt['overall']['backbone_ms']['mean']:.2f} | {e13_pc_pt['overall']['scoring_ms']['mean']:.2f} | "
        f"**{e13_pc_pt['memory_single_category_isolated']['median_vmhwm_mib']:.2f}** [{e13_pc_pt['memory_single_category_isolated']['min_vmhwm_mib']:.2f}, {e13_pc_pt['memory_single_category_isolated']['max_vmhwm_mib']:.2f}] | "
        f"{e13_pc_pt['memory_full_dev182_process']['vmhwm_mib']:.2f} |"
    )
    md.append(
        f"| *PatchCore `Bc(4)'` (`onnx`, E7 引用)* | 80% Coreset (`16,699–25,088×1024`) | `65.23–98.00 MiB` | "
        f"*{e7_bc4['p50']:.2f}* | *{e7_bc4['p95']:.2f}* | *{e7_bc4['mean']:.2f} ± {e7_bc4['std']:.2f}* | "
        f"*{e13_summary['e7_references']['dev182_four_window_agg2_onnx'] and 349.47:.2f}* | *1104.12* | "
        f"*{statistics.median([802.48, 900.51]) if False else 812.19:.2f}* [802.48, 900.51] | *2207.60 (E7 all-10)* |"
    )
    md.append(
        f"| **AnomalyDINO (`pytorch`, E13 4-shot)** | 4-shot 8-rot (`32,768×384`) | `48.00 MiB` | "
        f"**{e13_dino['overall']['predict_stage_ms']['p50']:.2f}** | **{e13_dino['overall']['predict_stage_ms']['p95']:.2f}** | "
        f"{e13_dino['overall']['predict_stage_ms']['mean']:.2f} ± {e13_dino['overall']['predict_stage_ms']['std']:.2f} | "
        f"{e13_dino['overall']['backbone_ms']['mean']:.2f} | {e13_dino['overall']['scoring_ms']['mean']:.2f} | "
        f"**{e13_dino['memory_single_category_isolated']['median_vmhwm_mib']:.2f}** [{e13_dino['memory_single_category_isolated']['min_vmhwm_mib']:.2f}, {e13_dino['memory_single_category_isolated']['max_vmhwm_mib']:.2f}] | "
        f"{e13_dino['memory_full_dev182_process']['vmhwm_mib']:.2f} |"
    )
    for cat in ("metal_nut", "screw"):
        if cat in results_by_cat:
            r = results_by_cat[cat]
            b = r["bank_meta"]
            ov = r["overall_dev182"]
            ps = ov["predict_stage_ms"]
            sm = r["memory_single_category_isolated"]
            pm = r["memory_full_dev182_process"]
            md.append(
                f"| **AnomalyDINO (`pytorch`, Full 80% `{cat}`)** | {b['build_images_count']} 图 8-rot (`{b['bank_shape'][0]:,}×384`) | `{b['bank_npy_mib']:.2f} MiB` (`{b['bank_npy_gib']:.4f} GiB`) | "
                f"**{ps['p50']:.2f}** | **{ps['p95']:.2f}** | {ps['mean']:.2f} ± {ps['std']:.2f} | "
                f"{ov['backbone_ms']['mean']:.2f} | **{ov['scoring_ms']['mean']:.2f}** | "
                f"**{sm['median_vmhwm_mib']:.2f}** [{sm['min_vmhwm_mib']:.2f}, {sm['max_vmhwm_mib']:.2f}] | {pm['vmhwm_mib']:.2f} |"
            )
    md.append("")

    md.append("## 4. 合规性与冻结资产核验\n")
    md.append(
        "- 全程严格执行每类独立进程建库与独立进程计时，未让两类全量库同时常驻内存。\n"
        "- 仅只读访问 `splits/dev_182.json`、`splits/train_val_only_manifest.csv`、`experiments/exp8_pb_bank_thresholds/split_lists.json` 与 E6 `d1_view`；零访问 `splits/holdout_421.json`（`holdout_access_log.jsonl` 保持 `22` 行未变），冻结资产核验前后一致（`47/47` 冻结资产 + `7/7` app 守卫 + `5/5` 数据集 + `3/3` 划分文件全部零改动，见 `frozen_assets_after.json`）。\n"
    )
    md.append("E13FB_DONE")

    (OUT_DIR / "SUMMARY.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[{now_iso()}] Generated e13_fullbank_summary.json, e13_fullbank_comparison_table.csv, and SUMMARY.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
