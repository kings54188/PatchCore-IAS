"""Command-line entry points. CPU-only by default; no downloads, no GPU."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import MODEL_CONFIGS, ROOT, config_hash, freeze_record, load_common, load_model
from .data import class_audit, load_manifest, make_splits, make_val_root
from .metrics import aupro, bootstrap_ci, image_metrics, mean_top1p, pixel_metrics
from .pipelines import AnomalyDinoPipeline, PCDinoPipeline

ART = ROOT / "artifacts"


def _repo_commit(path: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def cmd_check(_: argparse.Namespace) -> int:
    common = load_common()
    print("python:", sys.version.split()[0], "| platform:", platform.platform())
    for model in MODEL_CONFIGS:
        cfg = load_model(model)
        print(f"{model}: {cfg.get('name')} | sha256={config_hash(cfg)[:12]}")
        if "repo" in cfg:
            commit = _repo_commit(ROOT / cfg["repo"]["path"])
            ok = commit == cfg["repo"]["commit"]
            print(f"   repo={cfg['repo']['url']} expected={cfg['repo']['commit'][:12]} actual={(commit or 'missing')[:12]} ok={ok}")
    items = load_manifest(common["dataset"]["manifest"])
    print("manifest:", len(items), "rows; classes:", common["dataset"]["classes"])
    return 0


def cmd_audit(_: argparse.Namespace) -> int:
    common = load_common()
    items = load_manifest(common["dataset"]["manifest"])
    table = class_audit(items, common["dataset"]["classes"])
    print(json.dumps(table, ensure_ascii=False, indent=2))
    ART.mkdir(exist_ok=True)
    (ART / "data_audit.json").write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def cmd_splits(args: argparse.Namespace) -> int:
    common = load_common()
    items = load_manifest(common["dataset"]["manifest"])
    out = make_splits(items, common["dataset"]["classes"], args.shots, args.seeds)
    ART.mkdir(exist_ok=True)
    path = ART / "splits.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path, "| splits:", len(out["splits"]))
    return 0


def cmd_val_root(args: argparse.Namespace) -> int:
    common = load_common()
    items = load_manifest(common["dataset"]["manifest"])
    res = make_val_root(args.source, items, common["dataset"]["classes"], args.out, mode="dry-run" if args.dry_run else "symlink")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _fake_feature_fn(size: int = 32):
    """Deterministic synthetic feature extractor for CPU tests (no model, no download)."""
    def fn(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
        import cv2
        x = cv2.resize(np.asarray(img, dtype=np.float32), (size, size), interpolation=cv2.INTER_AREA)
        x = x / 255.0
        feats = []
        for i in range(size):
            for j in range(size):
                patch = x[i:i + 4, j:j + 4]
                feats.append([patch.mean(), patch.std(), float(x[i, j].mean()), i / size, j / size])
        return np.asarray(feats, dtype=np.float32), (size, size)
    return fn


def cmd_synthetic(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(0)
    normal = [rng.normal(128, 8, (224, 224, 3)).clip(0, 255).astype(np.uint8) for _ in range(3)]
    anomaly = []
    for img in normal[:2]:
        a = img.copy()
        a[80:140, 80:140] = 240
        anomaly.append(a)
    fn = _fake_feature_fn()
    report = {}
    m1 = PCDinoPipeline(fn, coreset_ratio=0.01, aggregation="max", seed=0)
    m1.build(normal)
    report["M1"] = {"bank": int(m1.bank.tokens.shape[0]), "normal": [m1.score(x)[0] for x in normal], "anomaly": [m1.score(x)[0] for x in anomaly]}
    m2 = AnomalyDinoPipeline(fn, mask=True, rotation=True)
    m2.build(normal)
    report["M2"] = {"bank": int(m2.bank.tokens.shape[0]), "normal": [m2.score(x)[0] for x in normal], "anomaly": [m2.score(x)[0] for x in anomaly]}
    # metric sanity on synthetic maps
    gts = [np.zeros((32, 32), int) for _ in normal] + [np.zeros((32, 32), int) for _ in anomaly]
    for g in gts[-2:]:
        g[10:18, 10:18] = 1
    maps = [m1.score(x)[1] for x in normal + anomaly]
    report["metrics"] = {"image": image_metrics([0] * len(normal) + [1] * len(anomaly), [m1.score(x)[0] for x in normal + anomaly]), "pixel": pixel_metrics(maps, gts), "aupro": aupro(maps, gts)}
    ART.mkdir(exist_ok=True)
    (ART / "synthetic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def cmd_freeze(_: argparse.Namespace) -> int:
    rec = freeze_record()
    ART.mkdir(exist_ok=True)
    (ART / "config_freeze.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("config sha256:", rec["sha256"])
    return 0


def cmd_gpu_plan(_: argparse.Namespace) -> int:
    print("BLOCKED: see docs/gpu_runbook.md; old commands are unsafe.")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="adrepro")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("audit").set_defaults(func=cmd_audit)
    sp = sub.add_parser("splits")
    sp.add_argument("--shots", type=int, nargs="+", default=[1])
    sp.add_argument("--seeds", type=int, nargs="+", default=[0])
    sp.set_defaults(func=cmd_splits)
    vr = sub.add_parser("val-root")
    vr.add_argument("--source", required=True)
    vr.add_argument("--out", required=True)
    vr.add_argument("--dry-run", action="store_true")
    vr.set_defaults(func=cmd_val_root)
    sub.add_parser("synthetic").set_defaults(func=cmd_synthetic)
    sub.add_parser("freeze").set_defaults(func=cmd_freeze)
    sub.add_parser("gpu-plan").set_defaults(func=cmd_gpu_plan)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
