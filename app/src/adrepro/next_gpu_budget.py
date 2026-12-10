"""Five-hour joint GPU budget built from local measurements and explicit literature.

Local PatchCore few-shot timings are CPU measurements; they are used only as a
conservative upper bound for a GPU run, never presented as GPU measurements.
AnomalyDINO estimates are from the paper's A40 table and are literature, not
local evidence. EfficientAD has no measured smoke, so it cannot be scheduled.
"""
from __future__ import annotations

import json
from pathlib import Path

from .gpu_budget import plan_joint_budget

FIVE_HOURS = 5 * 60 * 60
DEFAULT_RESERVE = 30 * 60
CATEGORIES = 5
SEEDS = 3
LOCAL_PATCHCORE_OVERHEAD_SECONDS = 5.0
ANOMALYDINO_LITERATURE = {
    "source": "Damm et al., WACV 2025, Table 9 (NVIDIA A40; 448, S): 1-shot bank 0.52s, 4-shot bank 1.58s, inference 0.060s/sample",
    "bank_1shot": 0.52,
    "bank_4shot": 1.58,
    "inference": 0.060,
    "fullshot_bank": 93.72,
}


def patchcore_fewshot_cpu_upper_bound(metrics_paths: dict[int, str | Path], *, samples_per_group: int = 40) -> dict:
    """Estimate 30 groups from measured CPU group metrics plus a fixed overhead."""
    per_shot = {}
    total = 0.0
    for shot, path in sorted(metrics_paths.items()):
        if shot not in (1, 4):
            raise ValueError("only 1/4-shot supported")
        data = json.loads(Path(path).read_text())
        metrics = data.get("metrics", data)
        count = metrics.get("count")
        build = metrics.get("bank_build_seconds")
        end_to_end = metrics.get("end_to_end_mean_seconds")
        if not all(isinstance(v, (int, float)) and v > 0 for v in (count, build, end_to_end)):
            raise ValueError(f"missing positive timing metrics: {path}")
        groups = CATEGORIES * SEEDS
        per_group = float(build) + int(count) * float(end_to_end) + LOCAL_PATCHCORE_OVERHEAD_SECONDS
        per_shot[str(shot)] = {"groups": groups, "per_group_seconds": per_group,
                               "total_seconds": groups * per_group, "samples_per_group": int(count),
                               "source": str(path), "evidence": "cpu_upper_bound"}
        total += groups * per_group
    if set(per_shot) != {"1", "4"}:
        raise ValueError("both 1-shot and 4-shot CPU metrics required")
    return {"total_seconds": total, "per_shot": per_shot,
            "assumption": f"CPU measurement used as conservative upper bound; {LOCAL_PATCHCORE_OVERHEAD_SECONDS}s per-group export/eval overhead."}


def anomalydino_literature_estimate(*, groups: int, bank_seconds: float, samples_per_group: int = 40,
                                    overhead_per_group: float = 5.0) -> dict:
    seconds = groups * (bank_seconds + samples_per_group * ANOMALYDINO_LITERATURE["inference"] + overhead_per_group)
    return {"seconds": seconds, "groups": groups, "samples_per_group": samples_per_group,
            "evidence": "literature", "source": ANOMALYDINO_LITERATURE["source"],
            "note": "Not a local measurement; use only if verified weights and a GPU smoke exist."}


def build_tasks(patchcore_seconds: float) -> list[dict]:
    dino_few_1 = anomalydino_literature_estimate(groups=CATEGORIES * SEEDS, bank_seconds=ANOMALYDINO_LITERATURE["bank_1shot"])
    dino_few_4 = anomalydino_literature_estimate(groups=CATEGORIES * SEEDS, bank_seconds=ANOMALYDINO_LITERATURE["bank_4shot"])
    dino_d1_few = dino_few_1["seconds"] + dino_few_4["seconds"]
    dino_d2_few = dino_d1_few
    dino_full = 5 * (ANOMALYDINO_LITERATURE["fullshot_bank"] + 40 * ANOMALYDINO_LITERATURE["inference"] + 10)
    return [
        {"id": "pc-five-class-analysis", "priority": "P0", "estimate_seconds": 120,
         "evidence": "cpu_upper_bound", "assets_ready": True, "note": "Existing v5 results only; no rerun."},
        {"id": "pc-fewshot-30", "priority": "P0", "estimate_seconds": patchcore_seconds,
         "evidence": "cpu_upper_bound", "assets_ready": True,
         "note": "30 isolated groups, CPU upper bound; GPU time to be remeasured."},
        {"id": "unified-eval-and-plots", "priority": "P0", "estimate_seconds": 120,
         "evidence": "cpu_upper_bound", "assets_ready": True, "note": "CSV/JSON/plots and identity checks."},
        {"id": "dino-d1-fewshot-30", "priority": "P1", "estimate_seconds": dino_d1_few,
         "evidence": "literature", "assets_ready": False, "missing": ["DINOv2 weights/architecture", "30-group runner"],
         "note": "D1 only; no D2 mixing."},
        {"id": "dino-d1-fullshot-5", "priority": "P1", "estimate_seconds": dino_full,
         "evidence": "literature", "assets_ready": False, "missing": ["DINOv2 weights/architecture"],
         "note": "Full-shot bank is large; paper reports 93.72s bank on A40."},
        {"id": "dino-d2-fewshot-30", "priority": "P2", "estimate_seconds": dino_d2_few,
         "evidence": "literature", "assets_ready": False, "missing": ["DINOv2 weights/architecture", "30-group runner"],
         "note": "Supplementary only; D2 is not in the D1 ranking."},
        {"id": "dino-d2-fullshot-5", "priority": "P2", "estimate_seconds": dino_full,
         "evidence": "literature", "assets_ready": False, "missing": ["DINOv2 weights/architecture"], "note": "Supplementary only."},
        {"id": "efficientad-200-step-smoke", "priority": "P2", "estimate_seconds": None,
         "evidence": "unknown", "assets_ready": False,
         "missing": ["teacher", "penalty data", "GPU smoke"], "note": "Must be measured before any formal arm."},
        {"id": "efficientad-formal-5", "priority": "P3", "estimate_seconds": None,
         "evidence": "unknown", "assets_ready": False,
         "missing": ["teacher", "penalty data", "200-step timing"], "note": "70000 steps per category; not schedulable."},
    ]


def build_budget(patchcore_metrics: dict[int, str | Path], *, remaining_seconds: float = FIVE_HOURS,
                 reserve_seconds: float = DEFAULT_RESERVE) -> dict:
    local = patchcore_fewshot_cpu_upper_bound(patchcore_metrics)
    tasks = build_tasks(local["total_seconds"])
    current = plan_joint_budget(tasks, remaining_seconds, reserve_seconds)
    conditional_tasks = []
    for task in tasks:
        item = dict(task)
        if item["id"].startswith("dino-"):
            item["assets_ready"] = True
        conditional_tasks.append(item)
    conditional = plan_joint_budget(conditional_tasks, remaining_seconds, reserve_seconds)
    return {
        "schema": "next-gpu-budget-v1",
        "remaining_seconds": remaining_seconds,
        "reserve_seconds": reserve_seconds,
        "local_patchcore": local,
        "anomalydino_literature": ANOMALYDINO_LITERATURE,
        "current_assets": current,
        "conditional_if_dino_assets_verified": conditional,
        "recommended_subset": [
            "P0: reuse v5 full-shot results; run 30 PatchCore D1 few-shot groups; analyze all groups.",
            "P1 after verified DINOv2 assets and a GPU smoke: AnomalyDINO D1 few-shot/full-shot.",
            "P2: AnomalyDINO D2 supplementary only, never in the D1 ranking.",
            "EfficientAD: only a 200-step smoke first; formal 70000-step arms remain unscheduled without measurements.",
        ],
        "notes": [
            "The PatchCore few-shot number is a CPU upper bound, not a GPU measurement.",
            "AnomalyDINO numbers are paper A40 literature values, not local measurements.",
            "Unknown EfficientAD durations are intentionally not guessed.",
            "Reserve covers evaluation, packaging, verification and buffer.",
        ],
    }


__all__ = ["patchcore_fewshot_cpu_upper_bound", "anomalydino_literature_estimate",
           "build_tasks", "build_budget", "FIVE_HOURS", "DEFAULT_RESERVE"]
