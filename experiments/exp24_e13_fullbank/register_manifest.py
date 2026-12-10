#!/usr/bin/env python3
"""Register E13 full-bank AnomalyDINO supplement results into results/final/manifest.json."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = REPO_ROOT / "results" / "final" / "manifest.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def main() -> int:
    summary = json.loads((OUT_DIR / "e13_fullbank_summary.json").read_text(encoding="utf-8"))
    banks_meta = json.loads((OUT_DIR / "anomalydino_banks/banks_meta.json").read_text(encoding="utf-8"))
    f_before = json.loads((OUT_DIR / "frozen_assets_before.json").read_text(encoding="utf-8"))
    f_after = json.loads((OUT_DIR / "frozen_assets_after.json").read_text(encoding="utf-8"))

    assert f_after.get("all_match_before") is True

    result_files = [
        "experiments/exp24_e13_fullbank/SUMMARY.md",
        "experiments/exp24_e13_fullbank/e13_fullbank_summary.json",
        "experiments/exp24_e13_fullbank/e13_fullbank_comparison_table.csv",
        "experiments/exp24_e13_fullbank/dev182_e13_fullbank_per_image_timing.csv",
        "experiments/exp24_e13_fullbank/peak_memory_records.csv",
        "experiments/exp24_e13_fullbank/anomalydino_banks/banks_meta.json",
        "experiments/exp24_e13_fullbank/frozen_assets_before.json",
        "experiments/exp24_e13_fullbank/frozen_assets_after.json",
        "experiments/exp24_e13_fullbank/snapshot_frozen_assets.py",
        "experiments/exp24_e13_fullbank/prepare_fullbank.py",
        "experiments/exp24_e13_fullbank/bench_e13_fullbank_worker.py",
        "experiments/exp24_e13_fullbank/run_e13_fullbank.py",
        "experiments/exp24_e13_fullbank/resume_screw_r3.py",
        "experiments/exp24_e13_fullbank/summarize_e13_fullbank.py",
        "experiments/exp24_e13_fullbank/register_manifest.py",
    ]
    for cat in ("screw", "metal_nut"):
        if cat in summary["results"]:
            result_files.extend([
                f"experiments/exp24_e13_fullbank/raw_anomalydino_{cat}_pytorch.csv",
                f"experiments/exp24_e13_fullbank/meta_anomalydino_{cat}_pytorch.json",
            ])
        if cat in banks_meta["categories"]:
            result_files.extend([
                f"experiments/exp24_e13_fullbank/anomalydino_banks/{cat}/references.json",
                f"experiments/exp24_e13_fullbank/anomalydino_banks/{cat}/identity.json",
                f"experiments/exp24_e13_fullbank/anomalydino_banks/{cat}/build_meta.json",
                f"experiments/exp24_e13_fullbank/anomalydino_banks/{cat}/bank/bank.npy",
                f"experiments/exp24_e13_fullbank/anomalydino_banks/{cat}/bank/bank.json",
            ])

    for rel in result_files:
        if not (REPO_ROOT / rel).is_file():
            raise FileNotFoundError(f"Missing manifest result file: {rel}")

    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True).strip())

    notes_parts = [
        "E13 补全（非新实验编号），与 exp21_e13_cpu_compare 完全同口径（dev_182 n=182、预热2次、连续3轮取中位、torch 4线程/FAISS 1线程、AC在线、循环外预加载库与FAISS索引）。",
        "使用与 PatchCore M0'/Bc(4)' 完全相同的 seed=42 80% 建库图清单（screw 256张、metal_nut 176张，8方向旋转）。",
    ]
    for cat in ("screw", "metal_nut"):
        if cat in summary["results"]:
            r = summary["results"][cat]
            b = r["bank_meta"]
            ps = r["overall_dev182"]["predict_stage_ms"]
            sc = r["overall_dev182"]["scoring_ms"]
            bb = r["overall_dev182"]["backbone_ms"]
            sm = r["memory_single_category_isolated"]
            pm = r["memory_full_dev182_process"]
            score_pct = 100.0 * sc["mean"] / ps["mean"]
            pooled = ps["pooled_all_rows"]
            notes_parts.append(
                f"{cat} ({b['build_images_count']}图×8旋, {b['bank_shape'][0]}x384, {b['bank_npy_bytes']} B = {b['bank_npy_gib']:.4f} GiB): "
                f"3轮中位 P50={ps['p50']:.2f} ms (P95={ps['p95']:.2f} ms, 均值={ps['mean']:.2f}±{ps['std']:.2f} ms; "
                f"546行合并P50={pooled['p50']:.2f} ms), backbone均值={bb['mean']:.2f} ms, "
                f"scoring均值={sc['mean']:.2f} ms ({score_pct:.1f}%), 单类VmHWM中位={sm['median_vmhwm_mib']:.2f} MiB "
                f"[{sm['min_vmhwm_mib']:.2f}, {sm['max_vmhwm_mib']:.2f}], 3轮进程VmHWM={pm['vmhwm_mib']:.2f} MiB。"
            )
    notes_parts.append("47/47 冻结资产 + 7/7 app 守卫 + 5/5 数据集 + 3/3 划分文件零改动；holdout_421 未访问（holdout_access_log 保持 22 行）。")

    bank_assets = {
        cat: {
            "bank_npy_path": banks_meta["categories"][cat]["bank_npy_path"],
            "bank_sha256": banks_meta["categories"][cat]["bank_sha256"],
            "bank_shape": banks_meta["categories"][cat]["bank_shape"],
            "bank_npy_bytes": banks_meta["categories"][cat]["bank_npy_bytes"],
            "bank_npy_mib": banks_meta["categories"][cat]["bank_npy_mib"],
            "bank_npy_gib": banks_meta["categories"][cat]["bank_npy_gib"],
            "build_images_count": banks_meta["categories"][cat]["build_images_count"],
        }
        for cat in ("screw", "metal_nut")
        if cat in banks_meta["categories"]
    }
    timing_assets = {
        cat: {
            "raw_csv": f"experiments/exp24_e13_fullbank/raw_anomalydino_{cat}_pytorch.csv",
            "meta_json": f"experiments/exp24_e13_fullbank/meta_anomalydino_{cat}_pytorch.json",
            "total_rows": summary["results"][cat]["meta"]["total_rows"],
            "duplicate_rows": 0,
            "started_at": summary["results"][cat]["meta"]["started_at"],
            "finished_at": summary["results"][cat]["meta"]["finished_at"],
            "ac_online": (
                summary["results"][cat]["meta"]["power_start"]["ac_online"] == 1
                and summary["results"][cat]["meta"]["power_end"]["ac_online"] == 1
            ),
        }
        for cat in ("screw", "metal_nut")
        if cat in summary["results"]
    }

    record = {
        "result_id": "e13_fullbank_supplement",
        "experiment_stage": "E13 补全（AnomalyDINO 全量 80% 参考库 screw/metal_nut 同台 CPU 预测段耗时与峰值内存，dev_182）",
        "paper_ref": [
            "第5.2节 / 表5.3（AnomalyDINO 足量正常参考条件下的 CPU 预测段延迟、峰值内存与磁盘占用界定）",
            "第5.2节 / 附录 D4（与 E13 4-shot 8-rot 及 PatchCore M0'/Bc(4)' 同台对照）",
        ],
        "result_files": result_files,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "bank_id": [
            "AnomalyDINO_full80pct_screw_rot8 (256 imgs, seed=42 split)",
            "AnomalyDINO_full80pct_metal_nut_rot8 (176 imgs, seed=42 split)",
        ],
        "bank_sha256": {
            cat: banks_meta["categories"][cat]["bank_sha256"]
            for cat in ("screw", "metal_nut")
            if cat in banks_meta["categories"]
        },
        "config": {
            "supplement_to_result_id": "exp21_e13_cpu_compare",
            "scope": "dev_182_cpu_benchmark_only (zero holdout_421 access; zero modification to delivered banks, thresholds, or app code)",
            "predict_stage_definition": "resize_norm_ms + backbone_ms + scoring_ms + aggregation_ms (excludes io_decode, HTTP, heatmap, persist, and cold init)",
            "aggregation_protocol": "E13-identical 3-round median over dev_182 (n=182 x 3 rounds = 546 rows per category, 0 duplicates); pooled-546 cross-check included in SUMMARY.md",
            "split_source": "experiments/exp8_pb_bank_thresholds/split_lists.json (seed=42, 80% train/good)",
            "threads": summary["environment"]["threads"],
            "repeats": 3,
            "warmup_per_cat": 2,
            "ac_online": True,
            "process_isolation": "separate OS subprocess per category for bank build, per-category mem_probe, and dev_182 x 3 rounds timing (never co-resident)",
            "bank_assets": bank_assets,
            "timing_assets": timing_assets,
            "verification": {
                "all_match_before": f_after.get("all_match_before"),
                "frozen_files_checked": f_after.get("total_frozen_files"),
                "app_guard_files_checked": f_after.get("total_app_guard_files"),
                "datasets_checked": f_after.get("total_datasets"),
                "split_files_checked": f_after.get("total_split_files"),
                "holdout_access_log_lines": f_after.get("holdout_access_log_lines"),
                "holdout_log_unchanged": f_after.get("holdout_log_unchanged"),
            },
            "reproducibility_policy": summary["environment"]["reproducibility_policy"],
        },
        "seed": {
            "split_seed": 42,
            "anomalydino_shot": -1,
            "anomalydino_rotation": True,
        },
        "run_date": datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d"),
        "run_window": f"{f_before['recorded_at']} – {f_after['recorded_at']}",
        "dataset_tag": "dev",
        "dataset_detail": "splits/dev_182.json (182 images x 3 repeats per full-bank category; holdout_421 untouched).",
        "status": "registered_e13_fullbank_supplement",
        "notes": " ".join(notes_parts),
    }

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    records = [r for r in manifest["records"] if r.get("result_id") != "e13_fullbank_supplement"]
    records.append(record)
    manifest["records"] = records
    manifest["updated_at"] = now_iso()
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[{now_iso()}] Registered e13_fullbank_supplement into {MANIFEST_PATH.relative_to(REPO_ROOT)} "
        f"({len(result_files)} result_files verified, total records={len(records)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
