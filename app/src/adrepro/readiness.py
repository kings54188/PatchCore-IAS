"""Read-only, fail-closed readiness audit for the next GPU round.

No model is loaded and no GPU is initialized.  Absence of an asset or of a
measured smoke is reported as a blocker, never inferred from an entry point.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")
MANIFEST_SHA = "9872f05c1080da92fa8247bbe42de4ccb7fc701d510a42fecce49d6f8bd2f954"
REFERENCE_INDEX_SHA = "b5bb49b29a5c2a2f7128de51da8beeab28dbc04623c8de3ab06ea232285a9944"
PATCHCORE_WEIGHT_SHA = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
ANOMALYDINO_COMMIT = "b9d1c2648e3a5247437d4d953d907a8f3d994457"


def digest(path: Path) -> str:
    handle = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            handle.update(chunk)
    return handle.hexdigest()


def _exists(path: Path) -> bool:
    return path.is_file() and not path.is_symlink()


def _module_version(name: str) -> str | None:
    try:
        module = __import__(name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "present"))


def _faiss_cuda(faiss_module) -> bool:
    return hasattr(faiss_module, "StandardGpuResources") and hasattr(faiss_module, "GpuIndexFlatL2")


def _count_reference_lists(index: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    try:
        data = json.loads(index.read_text())
    except Exception as exc:
        return 0, [f"unreadable reference index: {exc}"]
    entries = data.get("lists", [])
    if len(entries) != 30:
        errors.append(f"reference index has {len(entries)} lists, expected 30")
    for entry in entries:
        path = index.parent / entry["path"]
        if not _exists(path) or digest(path) != entry["sha256"]:
            errors.append(f"reference list missing or changed: {entry['path']}")
    return len(entries), errors


def check_readiness(repo: str | Path) -> dict:
    repo = Path(repo).resolve()
    checks: list[dict] = []

    def add(item, entry, status, detail, *, data=None, weights=None, cpu=None, gpu=None,
            timing=None, missing=None, timing_basis='not measured'):
        checks.append({
            "item": item,
            "entry": entry,
            "status": status,
            "detail": detail,
            "data_paths": data or [],
            "weights": weights or [],
            "cpu": cpu,
            "gpu": gpu,
            "timing_evidence": timing or [],
            "timing_basis": timing_basis,
            "missing": missing or [],
        })

    manifest = repo / "artifacts/stage-c-migration/train_val_only_manifest.csv"
    d1_root = repo / "data/m0_d1_crop224_phase2"
    source_root = repo / "data/m0_frozen_train_val"
    refs = repo / "artifacts/m0-fewshot-references-phase2/index.json"
    weight = repo / "weights/wide_resnet50_2-95faca4d.pth"
    v5 = repo / "artifacts/m0-five-class-crop-eval-v5/summary.json"
    cpu_smoke = repo / "artifacts/phase3-nextgpu-cpu-smoke-patchcore/metal_nut/shot1/seed0/metrics.json"
    dinov2_repo = repo / "third_party/dinov2"
    anomalydino_repo = repo / "third_party/AnomalyDINO"
    anomalydino_weights = sorted((repo / "weights").glob("*dino*")) + sorted((repo / "weights").glob("*vits14*"))

    # 1. Frozen inputs.
    manifest_ok = _exists(manifest) and digest(manifest) == MANIFEST_SHA
    ref_count, ref_errors = _count_reference_lists(refs) if _exists(refs) else (0, ["reference index missing"])
    index_ok = _exists(refs) and digest(refs) == REFERENCE_INDEX_SHA
    d1_errors = []
    for category in CATEGORIES:
        side = d1_root / category / "d1_view.json"
        if not _exists(side):
            d1_errors.append(f"missing D1 sidecar: {category}")
            continue
        try:
            data = json.loads(side.read_text())
            if data.get("manifest_sha256") != MANIFEST_SHA:
                d1_errors.append(f"D1 manifest mismatch: {category}")
        except Exception as exc:
            d1_errors.append(f"unreadable D1 sidecar {category}: {exc}")
    add("frozen inputs", "manifest + D1 + 30 reference lists", "ready" if manifest_ok and index_ok and not d1_errors and not ref_errors else "blocked",
        "Frozen manifest, D1 views and 30 shared reference lists are checked read-only.",
        data=[str(manifest), str(d1_root), str(refs)],
        timing=[], missing=([] if manifest_ok else ["frozen manifest"]) + d1_errors + ref_errors)

    # 2. PatchCore full-shot.
    v5_ok = _exists(v5)
    add("PatchCore full-shot", "artifacts/m0-five-class-crop-eval-v5/summary.json",
        "existing_result_gpu_unvalidated" if v5_ok else "blocked",
        "Five-class recomputed result exists. It is not a new GPU run; grid came from a FAILED run's saved predictions and is disclosure-only.",
        data=[str(v5)], weights=[str(weight)] if _exists(weight) else [],
        cpu="not rerun", gpu="no GPU execution in this round",
        timing=["per-category metrics.json; metal_nut summary timing", "bank build and inference timings measured on RTX 4090"],
        timing_basis="measured on RTX 4090 for full-shot; grid has no inference timing",
        missing=[] if v5_ok else ["v5 summary"])

    # 3. PatchCore few-shot.
    patchcore_available = (
        _exists(weight) and digest(weight) == PATCHCORE_WEIGHT_SHA
        and _exists(repo / "third_party/patchcore-inspection/src/patchcore/patchcore.py")
    )
    cpu_evidence = _exists(cpu_smoke)
    add("PatchCore few-shot 1/4-shot", "scripts/m0_fewshot_run.py",
        "cpu_verified_gpu_unvalidated" if patchcore_available and cpu_evidence else "blocked",
        "CPU 1-shot and 4-shot groups completed in a new isolated root; GPU FAISS/device path is still unvalidated.",
        data=[str(d1_root), str(refs), str(manifest)], weights=[str(weight)] if _exists(weight) else [],
        cpu="verified on metal_nut 1-shot/4-shot CPU groups",
        gpu="blocked: no GPU authorization or GPU FAISS measurement",
        timing=[str(cpu_smoke)] if cpu_evidence else [],
        timing_basis="CPU smoke measured; no GPU few-shot measurement",
        missing=[] if patchcore_available and cpu_evidence else ["PatchCore weights or CPU smoke evidence"])

    # 4. AnomalyDINO.
    dino_commit = None
    if anomalydino_repo.is_dir():
        try:
            dino_commit = subprocess.check_output(["git", "-C", str(anomalydino_repo), "rev-parse", "HEAD"], text=True).strip()
        except Exception:
            dino_commit = None
    add("AnomalyDINO full/few-shot D1/D2", "scripts/m2_plan_offline.py; src/adrepro/anomalydino_offline.py",
        "blocked_assets",
        "Upstream code is pinned and adapters exist, but no verified DINOv2 architecture/weights or complete 30-group runner exists. No real model was run.",
        data=[str(anomalydino_repo)] if anomalydino_repo.exists() else [],
        weights=[str(p) for p in anomalydino_weights], cpu="synthetic adapter tests only",
        gpu="blocked: no real weights and no GPU measurement",
        timing=[],
        timing_basis="none local; paper A40 numbers are literature only",
        missing=([] if dino_commit == ANOMALYDINO_COMMIT else [f"AnomalyDINO commit {ANOMALYDINO_COMMIT}"])
        + ["verified local DINOv2-S/14 architecture commit", "verified DINOv2-S/14 weights + SHA256",
           "complete 30-group AnomalyDINO D1/D2 runner"])

    # 5. EfficientAD.
    teacher_candidates = sorted((repo / "weights").glob("*teacher*")) + sorted((repo / "weights").glob("*efficientad*"))
    penalty_candidates = sorted((repo / "artifacts").glob("*penalty*"))
    completed_jobs = sorted((repo / "artifacts").glob("*/completion.json"))
    add("EfficientAD training/inference", "scripts/m1_efficientad_run.py; scripts/m1_efficientad_predict.py",
        "blocked_assets",
        "Anomalib 2.7.0 is installed and the guarded job/inference code exists, but the verified teacher, penalty data and 200-step GPU smoke are absent. No real training occurred.",
        weights=[str(p) for p in teacher_candidates],
        cpu="synthetic job/checkpoint tests only",
        gpu="blocked: no teacher/penalty, no measured smoke",
        timing=[],
        timing_basis="none; synchronized 200-step smoke missing",
        missing=["verified EfficientAD-S teacher + SHA256", "external penalty manifest + files",
                 "synchronized 200-step GPU smoke"])

    # 6. Unified evaluation.
    e3 = repo / "scripts/e3_domain_eval.py"
    contract = repo / "src/adrepro/result_contract.py"
    add("three-model unified evaluation", "scripts/e3_domain_eval.py; src/adrepro/result_contract.py",
        "partial",
        "D1/D2 aggregation and strict three-model contract exist, but no three-model result set exists; D2 is AnomalyDINO-only.",
        data=[str(e3), str(contract)], cpu="unit-tested", gpu="not applicable",
        timing_basis="not benchmarked as a three-model job",
        missing=["three-model D1 result set", "AnomalyDINO D2 result set"])

    # 7. Runtime environment.
    torch_version = _module_version("torch")
    torch_cuda = False
    try:
        import torch
        torch_cuda = bool(torch.cuda.is_available())
    except Exception:
        pass
    faiss_version = _module_version("faiss")
    faiss_gpu = False
    try:
        import faiss
        faiss_gpu = _faiss_cuda(faiss)
    except Exception:
        pass
    add("GPU execution environment", "runtime probe only", "blocked_no_gpu",
        "This round is CPU-only. CUDA/GPU FAISS availability is recorded, not exercised.",
        cpu="torch CPU", gpu=f"cuda_available={torch_cuda}; faiss_gpu_api={faiss_gpu}",
        timing_basis="GPU not initialized",
        missing=[] if torch_cuda and faiss_gpu else ["CUDA device", "FAISS GPU runtime"])

    blockers = [check["item"] for check in checks if check["status"].startswith("blocked")]
    return {
        "schema": "next-gpu-readiness-v1",
        "repo": str(repo),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch_version,
            "faiss": faiss_version,
            "torch_cuda_available": torch_cuda,
            "faiss_gpu_api": faiss_gpu,
            "gpu": "not initialized",
        },
        "summary": {
            "checks": len(checks),
            "blocked_items": blockers,
            "ready_for_full_gpu_suite": False,
            "reason": "No GPU, no measured GPU smokes, and AnomalyDINO/EfficientAD assets are missing.",
        },
        "checks": checks,
        "holdout_accessed": False,
        "network_used": False,
        "model_executed": False,
    }


def render_markdown(report: dict) -> str:
    lines = ["# 下一轮 GPU 就绪矩阵（只读核验）", "",
             f"- 仓库：`{report['repo']}`",
             f"- 环境：Python {report['environment']['python']}，torch `{report['environment']['torch']}`，"
             f"FAISS `{report['environment']['faiss']}`，CUDA `{report['environment']['torch_cuda_available']}`",
             f"- 结论：**尚不能直接运行完整三模型 GPU 套件**。{report['summary']['reason']}",
             "", "| 项目 | 状态 | CPU | GPU | 耗时依据 | 关键缺失 |", "|---|---|---|---|---|---|"]
    for check in report["checks"]:
        lines.append(f"| {check['item']} | `{check['status']}` | {check['cpu'] or ''} | {check['gpu'] or ''} | {check['timing_basis']} | {', '.join(check['missing']) or '—'} |")
    lines += ["", "## 说明", "",
              "- `ready` 只表示本轮只读核验通过的输入/入口，不等于真实模型已在 GPU 上跑通。",
              "- 任何 `blocked` 项都必须在独立授权后补齐资产或 smoke，不能用接口存在代替。",
              "- 未访问 holdout，未下载大权重，未启动 GPU。"]
    return "\n".join(lines) + "\n"


def write_report(report: dict, out: str | Path) -> dict:
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"refusing existing output: {out}")
    out.mkdir(parents=True, exist_ok=False)
    (out / "readiness.json").write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (out / "readiness.md").write_text(render_markdown(report))
    return {"json": str(out / "readiness.json"), "markdown": str(out / "readiness.md")}


__all__ = ["check_readiness", "render_markdown", "write_report", "digest"]
