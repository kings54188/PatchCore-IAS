"""Config loading, validation and hashing. No GPU, no network."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
MODEL_CONFIGS = {
    "M0": "m0_patchcore.yaml",
    "M1": "m1_pcdino.yaml",
    "M2": "m2_anomalydino.yaml",
}
REQUIRED = {
    "M0": ["repo", "backbone", "layers", "resize", "imagesize", "coreset", "anomaly_scorer_num_nn"],
    "M1": ["backbone", "input", "pipeline", "metrics"],
    "M2": ["repo", "backbone", "input", "preprocess", "knn", "aggregation"],
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return data


def load_common() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "common.yaml")


def load_model(model: str) -> dict[str, Any]:
    model = model.upper()
    if model not in MODEL_CONFIGS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODEL_CONFIGS)}")
    cfg = load_yaml(CONFIG_DIR / MODEL_CONFIGS[model])
    missing = [k for k in REQUIRED[model] if k not in cfg]
    if missing:
        raise ValueError(f"{model} config missing keys: {missing}")
    return cfg


def load_ablations() -> dict[str, Any]:
    return load_yaml(CONFIG_DIR / "ablations.yaml")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def config_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def freeze_record(models: list[str] | None = None) -> dict[str, Any]:
    models = models or list(MODEL_CONFIGS)
    record = {
        "common": load_common(),
        "models": {m: load_model(m) for m in models},
        "ablations": load_ablations(),
    }
    return {
        "sha256": config_hash(record),
        "files": {m: str(CONFIG_DIR / MODEL_CONFIGS[m]) for m in models},
        "record": record,
    }
