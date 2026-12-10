"""Complete AnomalyDINO group runner for verified local assets.

The runner is model-agnostic at the boundary: tests can inject a synthetic
patch-token encoder, while the CLI loads a verified local DINOv2-S/14 via
``torch.hub.load(..., source='local', pretrained=False)`` and a strict state
dict.  It never downloads weights and never enumerates unlisted images.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from pathlib import Path, PurePosixPath

from PIL import Image

from .anomalydino_offline import build_bank, run_d1_predictions, run_d2_predictions
from .d1_inference import canonical, sha
from .domain_eval import evaluate_d1
from .anomalydino_offline import evaluate_d2_verified
from .domains import validate_d1_view


def _relative_reference(category: str, value: str) -> str:
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("unsafe reference path")
    if len(path.parts) == 4 and path.parts[0] == category and path.parts[1:3] == ("train", "good"):
        return "/".join(path.parts[1:])
    if len(path.parts) == 3 and path.parts[:2] == ("train", "good"):
        return str(path)
    raise ValueError(f"reference must be {category}/train/good/... or train/good/...: {value}")


def build_identity(*, category: str, domain: str, shot: int, seed: int | None,
                   reference_file: str | Path, d1_category: str | Path, source_category: str | Path,
                   frozen_manifest_sha256: str, weights_sha256: str, model_name: str,
                   faiss_backend: str, device: str) -> tuple[dict, bytes]:
    """Verify a reference list and construct the run identity without sampling."""
    if domain not in ("d1", "d2") or shot not in (-1, 1, 4):
        raise ValueError("invalid domain or shot")
    if shot == -1 and seed is not None:
        raise ValueError("full-shot reference_seed must be None")
    if shot != -1 and seed not in (0, 1, 2):
        raise ValueError("few-shot reference_seed must be 0/1/2")
    reference_file = Path(reference_file)
    if reference_file.is_symlink() or not reference_file.is_file():
        raise ValueError("reference manifest missing or symlink")
    reference_bytes = reference_file.read_bytes()
    ref = json.loads(reference_bytes)
    if (ref.get("category") != category or ref.get("shot") != shot
            or ref.get("reference_seed") != seed
            or ref.get("manifest_sha256") != frozen_manifest_sha256):
        raise ValueError("reference manifest identity mismatch")
    entries = ref.get("references", [])
    if not entries or (shot != -1 and len(entries) != shot):
        raise ValueError("wrong reference count")
    side = validate_d1_view(Path(d1_category))
    if side.get("category") != category or side.get("manifest_sha256") != frozen_manifest_sha256:
        raise ValueError("D1 sidecar identity mismatch")
    selected = []
    for order, item in enumerate(entries):
        rel = _relative_reference(category, item["path"])
        record = side["files"].get(rel)
        if not record or record.get("kind") != "image":
            raise ValueError(f"missing D1 sidecar record: {rel}")
        source = Path(source_category) / rel
        if source.is_symlink() or not source.is_file() or sha(source.read_bytes()) != item["sha256"]:
            raise ValueError(f"reference source hash mismatch: {rel}")
        if item.get("order") != order:
            raise ValueError("reference order mismatch")
        selected.append({"path": rel, "source_sha256": item["sha256"],
                         "d1_sha256": record["derived_sha256"]})
    if len({item["path"] for item in selected}) != len(selected):
        raise ValueError("duplicate reference")
    identity = {
        "category": category, "domain": domain,
        "experiment": "fullshot" if shot == -1 else "fewshot",
        "shot": shot, "reference_seed": seed,
        "reference_manifest_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        "references": selected,
        "d1_sidecar_sha256": sha((Path(d1_category) / "d1_view.json").read_bytes()),
        "frozen_manifest_sha256": frozen_manifest_sha256,
        "weights_sha256": weights_sha256, "model_name": model_name,
        "model_config": {"name": model_name, "shorter_edge": 448, "patch_size": 14,
                         "faiss": "gpu_GpuIndexFlatL2" if faiss_backend == "gpu" else "cpu_IndexFlatL2",
                         "backend": "gpu" if device == "cuda" else "cpu", "k": 1},
        "protocol_version": "crop224-empty-gt-v4",
    }
    return identity, reference_bytes


def load_local_dinov2(repo: str | Path, weights: str | Path, expected_sha256: str, *,
                      device: str = "cpu", model_name: str = "dinov2_vits14"):
    import torch
    from .offline import load_dino
    if model_name != "dinov2_vits14":
        raise ValueError("only dinov2_vits14 is declared")
    model = load_dino(repo, weights, expected_sha256, model_name)
    model.eval()
    if getattr(model, "patch_size", 14) != 14 or getattr(model, "embed_dim", 384) != 384:
        raise ValueError("local model is not DINOv2-S/14 with 384-dim tokens")
    model._adrepro_local_weights_sha256 = expected_sha256
    model._adrepro_model_name = model_name
    model._adrepro_feature_dim = 384
    model._adrepro_weights_bytes = Path(weights).stat().st_size
    return model.to(torch.device(device))


def _frozen_val_rows(manifest: str | Path, identity: dict, category: str) -> list[dict]:
    path = Path(manifest)
    if path.is_symlink() or not path.is_file():
        raise ValueError("frozen manifest missing or symlink")
    data = path.read_bytes()
    if sha(data) != identity["frozen_manifest_sha256"]:
        raise ValueError("frozen manifest mismatch")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    if any(row["split"] not in ("train", "val") for row in rows):
        raise ValueError("unauthorized split")
    val = [dict(row, id=row["image"], label=int(row["label"])) for row in rows
           if row["category"] == category and row["split"] == "val"]
    if not val:
        raise ValueError("no validation rows")
    return val


def run_group(model, identity: dict, reference_file: str | Path, *,
              d1_category: str | Path, source_category: str | Path,
              manifest: str | Path, group: str | Path, rotation: bool = False,
              faiss_backend: str = "cpu", synchronize=None, telemetry=None) -> Path:
    """Build bank, predict and evaluate one D1 or D2 group; never overwrite."""
    group = Path(group)
    if group.exists() or group.is_symlink():
        raise FileExistsError(f"refusing existing group: {group}")
    if identity.get("domain") not in ("d1", "d2"):
        raise ValueError("invalid domain")
    group.mkdir(parents=True, exist_ok=False)
    identity = dict(identity, rotation=bool(rotation))
    reference_bytes = Path(reference_file).read_bytes()
    if hashlib.sha256(reference_bytes).hexdigest() != identity["reference_manifest_sha256"]:
        raise ValueError("reference manifest changed")
    with (group / "references.json").open("xb") as handle:
        handle.write(reference_bytes)
    build_bank(model, identity, reference_file, d1_category, source_category, group / "bank", rotation=rotation)
    if identity["domain"] == "d1":
        predictions = run_d1_predictions(model, identity, d1_category, group,
                                         faiss_backend=faiss_backend, synchronize=synchronize,
                                         telemetry=telemetry)
        rows = _frozen_val_rows(manifest, identity, identity["category"])
        result = evaluate_d1(rows, d1_category, predictions, category=identity["category"])
    else:
        predictions = run_d2_predictions(model, identity, source_category, manifest, group,
                                         faiss_backend=faiss_backend, synchronize=synchronize,
                                         telemetry=telemetry)
        result = evaluate_d2_verified(manifest, source_category, predictions, identity["category"])
    bank_meta = json.loads((group / "bank/bank.json").read_text())
    report = {
        "status": "complete",
        "identity": dict(identity, bank_sha256=bank_meta["bank_file_sha256"]),
        "metrics": result,
        "synthetic_model": identity.get("model_name") == "synthetic_test",
    }
    target = group / "metrics.json"
    with target.open("xb") as handle:
        handle.write(canonical(report))
    return target


__all__ = ["build_identity", "load_local_dinov2", "run_group"]
