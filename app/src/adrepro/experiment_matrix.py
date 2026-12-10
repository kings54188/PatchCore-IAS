"""Unified next-GPU experiment matrix, fail-closed status inspection, and resume text.

This module never executes a model and never creates a run directory.  It only
builds an auditable plan, inspects existing on-disk state, and emits exact
commands.  A run is never overwritten: an existing directory is either
``complete``, resumable ``incomplete``, or ``review_required``.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")
MODELS = ("m0_patchcore", "m1_efficientad", "m2_anomalydino")
SHOTS = (1, 4)
SEEDS = (0, 1, 2)
DOMAINS = ("d1", "d2")
SCHEMA = "next-gpu-experiment-matrix-v1"

PATCHCORE_FEWSHOT_REQUIRED = {
    "references.json", "bank/bank.npy", "bank/bank.json",
    "inference/predictions.json", "inference/run.json", "metrics.json",
}
EFFICIENTAD_REQUIRED = {
    "split.json", "penalty_manifest.json", "teacher_statistics.json",
    "calibration.json", "final/checkpoint.pt", "final/metadata.json", "completion.json",
}
ANOMALYDINO_REQUIRED = {"references.json", "bank/bank.npy", "inference/predictions.json", "metrics.json"}


def _entry(
    *,
    model: str,
    domain: str,
    regime: str,
    category: str,
    shot: int | None,
    seed: int | None,
    run_dir: str | None,
    entry: str | None,
    status: str,
    priority: str,
    required: Iterable[str] = (),
    missing: Iterable[str] = (),
    evidence: Iterable[str] = (),
    estimate_seconds: float | None = None,
    estimate_source: str = "unknown",
    resume_supported: bool = False,
    note: str = "",
) -> dict:
    suffix = f"shot{shot}-seed{seed}" if regime == "fewshot" else "fullshot"
    ident = f"{model}-{domain}-{regime}-{category}-{suffix}"
    return {
        "id": ident,
        "model": model,
        "domain": domain,
        "regime": regime,
        "category": category,
        "shot": shot,
        "seed": seed,
        "run_dir": run_dir,
        "entry": entry,
        "status": status,
        "priority": priority,
        "required_outputs": sorted(required),
        "missing_assets": sorted(missing),
        "evidence": sorted(evidence),
        "estimate_seconds": estimate_seconds,
        "estimate_source": estimate_source,
        "resume_supported": resume_supported,
        "note": note,
    }


def _patchcore_fewshot_commands(root: Path, category: str, shot: int, seed: int) -> dict:
    common = (
        "python scripts/m0_fewshot_run.py"
        " --index artifacts/m0-fewshot-references-phase2/index.json"
        " --d1-root data/m0_d1_crop224_phase2"
        " --source-view data/m0_frozen_train_val"
        " --manifest artifacts/stage-c-migration/train_val_only_manifest.csv"
        " --weights weights/wide_resnet50_2-95faca4d.pth"
        f" --out {root}"
        f" --category {category} --shot {shot} --seed {seed} --backend gpu"
    )
    return {
        "fresh": common + " # append --execute-gpu-authorized only after approval",
        "resume": common + " --resume --confirm-resume # append --execute-gpu-authorized only after approval",
        "cpu_verified": common.replace(" --backend gpu", " --backend cpu"),
    }


def build_matrix(root: str | Path, *, include_existing: bool = True) -> dict:
    """Build all planned groups without touching the filesystem outside reads."""
    root = Path(root)
    entries: list[dict] = []

    if include_existing:
        entries.append(
            _entry(
                model="m0_patchcore",
                domain="d1",
                regime="fullshot",
                category="five_class",
                shot=None,
                seed=None,
                run_dir=None,
                entry="reuse artifacts/m0-five-class-crop-eval-v5/summary.json",
                status="reuse_existing",
                priority="P0",
                evidence=[
                    "artifacts/m0-five-class-crop-eval-v5/summary.json",
                    "artifacts/m0-five-class-crop-eval-v5/summary.csv",
                ],
                note="Canonical recomputed five-class full-shot result. Do not rerun or overwrite.",
            )
        )

    for category in CATEGORIES:
        for shot in SHOTS:
            for seed in SEEDS:
                rel = f"{category}/shot{shot}/seed{seed}"
                entries.append(
                    _entry(
                        model="m0_patchcore",
                        domain="d1",
                        regime="fewshot",
                        category=category,
                        shot=shot,
                        seed=seed,
                        run_dir=rel,
                        entry="scripts/m0_fewshot_run.py",
                        status="cpu_verified",
                        priority="P0",
                        required=PATCHCORE_FEWSHOT_REQUIRED,
                        evidence=[
                            "CPU smoke artifacts/phase3-nextgpu-cpu-smoke-patchcore/metal_nut/shot1/seed0/metrics.json",
                            "tests/test_fewshot_run.py",
                        ],
                        estimate_seconds=None,
                        estimate_source="no GPU measurement; CPU smoke exists",
                        resume_supported=True,
                        note="CPU runner is verified; GPU FAISS/device path is not.",
                    )
                )

    # AnomalyDINO and EfficientAD are represented so their blockers are explicit,
    # not hidden behind "interface exists".
    for category in CATEGORIES:
        for domain in DOMAINS:
            entries.append(
                _entry(
                    model="m2_anomalydino",
                    domain=domain,
                    regime="fullshot",
                    category=category,
                    shot=None,
                    seed=None,
                    run_dir=f"m2_anomalydino/{domain}/fullshot/{category}",
                    entry=None,
                    status="blocked_assets",
                    priority="P2" if domain == "d2" else "P1",
                    required=ANOMALYDINO_REQUIRED,
                    missing=[
                        "verified local DINOv2-S/14 architecture commit",
                        "verified DINOv2-S/14 weight file and SHA256",
                        "complete 30-group AnomalyDINO runner",
                    ],
                    note="Only preflight/adapter code exists; no real model has been executed.",
                )
            )
            for shot in SHOTS:
                for seed in SEEDS:
                    entries.append(
                        _entry(
                            model="m2_anomalydino",
                            domain=domain,
                            regime="fewshot",
                            category=category,
                            shot=shot,
                            seed=seed,
                            run_dir=f"m2_anomalydino/{domain}/fewshot/{category}/shot{shot}/seed{seed}",
                            entry=None,
                            status="blocked_assets",
                            priority="P1" if domain == "d1" else "P2",
                            required=ANOMALYDINO_REQUIRED,
                            missing=[
                                "verified local DINOv2-S/14 architecture commit",
                                "verified DINOv2-S/14 weight file and SHA256",
                                "complete 30-group AnomalyDINO runner",
                            ],
                            note="D2 is a declared padding/full-frame variant, not upstream native D2.",
                        )
                    )
        entries.append(
            _entry(
                model="m1_efficientad",
                domain="d1",
                regime="fullshot",
                category=category,
                shot=None,
                seed=None,
                run_dir=f"m1_efficientad/d1/fullshot/{category}",
                entry="scripts/m1_efficientad_run.py",
                status="blocked_assets",
                priority="P2",
                required=EFFICIENTAD_REQUIRED,
                missing=[
                    "verified EfficientAD-S teacher weight and SHA256",
                    "external penalty-image manifest and files",
                    "measured synchronized 200-step GPU smoke",
                ],
                note="No formal training or real-data inference has been executed.",
            )
        )

    ids = [e["id"] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate experiment IDs")
    dirs = [e["run_dir"] for e in entries if e["run_dir"]]
    if len(dirs) != len(set(dirs)):
        raise ValueError("duplicate run directories")
    counts: dict[str, int] = {}
    for entry in entries:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    return {
        "schema": SCHEMA,
        "protocol_version": "crop224-empty-gt-v4",
        "matrix_root": str(root),
        "count": len(entries),
        "status_counts": counts,
        "entries": entries,
        "rules": [
            "Never write into an existing run directory.",
            "A completed run cannot be resumed; start a new, separately named run.",
            "GPU flags are not authorization; add them only after explicit approval.",
            "D2 never enters the three-model D1 ranking.",
            "Synthetic/smoke results never enter formal comparisons.",
        ],
    }


def inspect_run_dir(run_dir: str | Path, *, required: Iterable[str] = ()) -> dict:
    """Read-only state inspection. Unknown directories are not adopted."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return {"state": "pending", "errors": []}
    if run_dir.is_symlink() or not run_dir.is_dir():
        return {"state": "review_required", "errors": ["not a real directory"]}
    state_path = run_dir / "state.json"
    legacy_path = run_dir / "run_state.json"
    if state_path.is_file() and not state_path.is_symlink():
        try:
            state = json.loads(state_path.read_text())
        except Exception as exc:
            return {"state": "review_required", "errors": [f"unreadable state: {exc}"]}
        status = state.get("status")
        files = state.get("files", {})
        if status == "complete":
            missing = sorted(set(required) - set(files) - {"state.json", "identity.json", ".lock"})
            if missing:
                return {"state": "review_required", "errors": [f"complete but missing: {missing}"]}
            return {"state": "complete", "status": status, "registered_files": len(files)}
        if status in ("pending", "running", "failed"):
            return {"state": "incomplete", "status": status, "registered_files": len(files),
                    "errors": sorted(set(required) - set(files))}
        return {"state": "review_required", "errors": [f"unexpected status: {status!r}"]}
    if legacy_path.is_file() and not legacy_path.is_symlink():
        try:
            state = json.loads(legacy_path.read_text())
        except Exception as exc:
            return {"state": "review_required", "errors": [f"unreadable legacy state: {exc}"]}
        status = state.get("status")
        if status == "COMPLETE":
            return {"state": "complete", "status": status}
        if status in ("NEW", "RUNNING", "INTERRUPTED", "FAILED"):
            return {"state": "incomplete", "status": status}
        return {"state": "review_required", "errors": [f"unexpected legacy status: {status!r}"]}
    return {"state": "review_required", "errors": ["run directory without registered state"]}


def inspect_matrix(plan: dict, *, required_by_model: dict | None = None) -> dict:
    required_by_model = required_by_model or {
        "m0_patchcore": PATCHCORE_FEWSHOT_REQUIRED,
        "m1_efficientad": EFFICIENTAD_REQUIRED,
        "m2_anomalydino": ANOMALYDINO_REQUIRED,
    }
    base = Path(plan["matrix_root"])
    rows = []
    for entry in plan["entries"]:
        if entry["status"] == "reuse_existing" or not entry["run_dir"]:
            rows.append(dict(entry, inspected={"state": entry["status"], "errors": []}))
            continue
        target = base / entry["run_dir"]
        if entry["status"] == "blocked_assets" and not target.exists():
            rows.append(dict(entry, inspected={"state": "blocked_assets", "errors": []}))
            continue
        state = inspect_run_dir(target, required=required_by_model.get(entry["model"], ()))
        rows.append(dict(entry, inspected=state))
    counts: dict[str, int] = {}
    for row in rows:
        key = row["inspected"]["state"]
        counts[key] = counts.get(key, 0) + 1
    return {"schema": "next-gpu-experiment-status-v1", "counts": counts, "entries": rows}


def commands_for(entry: dict, *, root: str | Path) -> dict:
    """Return fresh/resume command templates for one entry; never execute them."""
    if entry["model"] == "m0_patchcore" and entry["regime"] == "fewshot":
        return _patchcore_fewshot_commands(Path(root), entry["category"], entry["shot"], entry["seed"])
    return {}


def write_plan(plan: dict, out: str | Path, *, status: dict | None = None) -> dict:
    """Write JSON/CSV/shell text to a new directory; never overwrite."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing plan directory: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "experiments.json").write_text(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (out / "experiments.csv").open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "model", "domain", "regime", "category", "shot", "seed", "status", "priority",
                         "run_dir", "entry", "missing_assets", "note"])
        for entry in plan["entries"]:
            writer.writerow([entry["id"], entry["model"], entry["domain"], entry["regime"], entry["category"],
                             "" if entry["shot"] is None else entry["shot"], "" if entry["seed"] is None else entry["seed"],
                             entry["status"], entry["priority"], entry["run_dir"] or "", entry["entry"] or "",
                             ";".join(entry["missing_assets"]), entry["note"]])
    lines = ["#!/usr/bin/env bash", "# Generated templates only. Do not run without explicit GPU authorization.", "set -euo pipefail", ""]
    for entry in plan["entries"]:
        cmds = commands_for(entry, root=plan["matrix_root"])
        if not cmds:
            continue
        lines.append(f"# {entry['id']} ({entry['status']})")
        if entry["status"] == "cpu_verified":
            lines.append("# CPU evidence only: " + cmds["cpu_verified"])
        lines.append("# fresh:  " + cmds["fresh"])
        lines.append("# resume: " + cmds["resume"])
        lines.append("")
    (out / "resume_commands.sh").write_text("\n".join(lines))
    if status is not None:
        (out / "status.json").write_text(json.dumps(status, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return {"plan": str(out / "experiments.json"), "csv": str(out / "experiments.csv"),
            "commands": str(out / "resume_commands.sh")}


__all__ = [
    "CATEGORIES", "MODELS", "SHOTS", "SEEDS", "DOMAINS", "SCHEMA",
    "PATCHCORE_FEWSHOT_REQUIRED", "EFFICIENTAD_REQUIRED", "ANOMALYDINO_REQUIRED",
    "build_matrix", "inspect_run_dir", "inspect_matrix", "commands_for", "write_plan",
]
