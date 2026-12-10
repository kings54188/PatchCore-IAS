"""Manifest-driven data audit, few-shot splits, and a val-only MVTec view.

The frozen manifest contains only train/good and the 519-image val split.
The 1206-image holdout is never referenced here.
"""
from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

FIELDS = ["category", "split", "label", "defect_type", "image", "mask", "width", "height"]

# Static MVTec defect-type lists for the four industrial classes (from the official
# AnomalyDINO get_dataset_info). Used only to create empty test/ dirs so the official
# evaluator can list every type; the actual val files still come from the manifest.
DEFECT_TYPES = {
    "metal_nut": ["bent", "color", "flip", "scratch"],
    "screw": ["manipulated_front", "scratch_head", "scratch_neck", "thread_side", "thread_top"],
    "cable": ["bent_wire", "cable_swap", "combined", "cut_inner_insulation",
              "cut_outer_insulation", "missing_cable", "missing_wire", "poke_insulation"],
    "transistor": ["bent_lead", "cut_lead", "damaged_case", "misplaced"],
}


@dataclass(frozen=True)
class Item:
    category: str
    split: str
    label: int
    defect_type: str
    image: str
    mask: str
    width: int
    height: int


def load_manifest(path: str | Path) -> list[Item]:
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    items = [
        Item(
            category=r["category"],
            split=r["split"],
            label=int(r["label"]),
            defect_type=r["defect_type"],
            image=r["image"],
            mask=r["mask"],
            width=int(r["width"]),
            height=int(r["height"]),
        )
        for r in rows
    ]
    if not items:
        raise ValueError("empty manifest")
    if any(i.split not in {"train", "val"} for i in items):
        raise ValueError("manifest must contain only train and val (holdout is locked)")
    return items


def class_audit(items: Iterable[Item], classes: list[str]) -> list[dict[str, Any]]:
    by = defaultdict(list)
    for it in items:
        if it.category in classes:
            by[it.category].append(it)
    out = []
    for cat in classes:
        rows = by.get(cat, [])
        train = [r for r in rows if r.split == "train"]
        val = [r for r in rows if r.split == "val"]
        defects = sorted({r.defect_type for r in val if r.label == 1})
        out.append(
            {
                "category": cat,
                "train_normal": sum(1 for r in train if r.label == 0),
                "val_normal": sum(1 for r in val if r.label == 0),
                "val_anomaly": sum(1 for r in val if r.label == 1),
                "val_total": len(val),
                "defect_types": defects,
                "masks_present": all(bool(r.mask) for r in val if r.label == 1),
                "image_sizes": sorted({(r.width, r.height) for r in rows})[:5],
            }
        )
    return out


def sorted_train(items: Iterable[Item], category: str) -> list[Item]:
    return sorted((i for i in items if i.category == category and i.split == "train" and i.label == 0), key=lambda x: x.image)


def few_shot_refs(items: Iterable[Item], category: str, shot: int, seed: int) -> list[Item]:
    """Official AnomalyDINO selection: sorted(listdir)[seed*n:(seed+1)*n]."""
    refs = sorted_train(items, category)
    if shot == -1:
        return refs
    start, end = seed * shot, (seed + 1) * shot
    chosen = refs[start:end]
    if len(chosen) < shot:
        raise ValueError(f"{category}: only {len(chosen)} refs at shot={shot}, seed={seed}")
    return chosen


def val_items(items: Iterable[Item], category: str) -> tuple[list[Item], list[Item]]:
    val = [i for i in items if i.category == category and i.split == "val"]
    return [i for i in val if i.label == 0], [i for i in val if i.label == 1]


def make_splits(items: list[Item], classes: list[str], shots: list[int], seeds: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"classes": classes, "splits": []}
    for cat in classes:
        good, anomaly = val_items(items, cat)
        for shot in shots:
            for seed in seeds:
                refs = few_shot_refs(items, cat, shot, seed)
                out["splits"].append(
                    {
                        "category": cat,
                        "shot": shot,
                        "seed": seed,
                        "ref_images": [r.image for r in refs],
                        "val_good": [r.image for r in good],
                        "val_anomaly": [{"image": r.image, "mask": r.mask, "defect_type": r.defect_type} for r in anomaly],
                        "counts": {"refs": len(refs), "val_good": len(good), "val_anomaly": len(anomaly)},
                    }
                )
    # integrity: every path must be a manifest path, and no holdout path exists in the manifest
    allowed = {i.image for i in items} | {i.mask for i in items if i.mask}
    for s in out["splits"]:
        for p in s["ref_images"] + s["val_good"]:
            if p not in allowed:
                raise ValueError(f"split path not in manifest: {p}")
    return out


def make_val_root(source_root: str | Path, items: list[Item], classes: list[str], out_root: str | Path, mode: str = "symlink") -> dict[str, Any]:
    """Build an MVTec-compatible view containing ONLY train + val members.

    The holdout files are never opened: only paths present in the frozen manifest
    are linked. `mode="dry-run"` returns the plan without touching the filesystem.
    """
    if mode not in {"symlink", "dry-run"}:
        raise ValueError("mode must be symlink or dry-run")
    source_root = Path(source_root)
    out_root = Path(out_root)
    if mode == "symlink" and (out_root.exists() or out_root.is_symlink()):
        raise ValueError(f"refusing existing output root: {out_root}")
    plan = []
    for cat in classes:
        rows = [i for i in items if i.category == cat]
        for it in rows:
            image = Path(it.image)
            expected = ("train", "good") if it.split == "train" else ("test", it.defect_type)
            if image.is_absolute() or ".." in image.parts or len(image.parts) != 3 or image.parts[:2] != expected:
                raise ValueError(f"invalid image path: {it.image}")
            if it.mask and it.mask != f"ground_truth/{it.defect_type}/{image.stem}_mask.png":
                raise ValueError(f"invalid mask path: {it.mask}")
            src = source_root / cat / it.image
            if not src.resolve().is_relative_to((source_root / cat).resolve()):
                raise ValueError(f"source path escapes category: {src}")
            if not src.exists():
                raise FileNotFoundError(f"missing source: {src}")
            dst = out_root / cat / it.image
            plan.append((src, dst))
            if it.mask:
                m_src = source_root / cat / it.mask
                if not m_src.resolve().is_relative_to((source_root / cat).resolve()):
                    raise ValueError(f"mask path escapes category: {m_src}")
                if not m_src.exists():
                    raise FileNotFoundError(f"missing mask: {m_src}")
                plan.append((m_src, out_root / cat / it.mask))
    if mode == "dry-run":
        return {"files": len(plan), "root": str(out_root), "mode": mode}
    for src, dst in plan:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            continue
        os.symlink(src.resolve(), dst)
    # create all defect dirs (empty allowed) so the official evaluator can list them
    for cat in classes:
        for defect in DEFECT_TYPES.get(cat, []):
            (out_root / cat / "test" / defect).mkdir(parents=True, exist_ok=True)
            (out_root / cat / "ground_truth" / defect).mkdir(parents=True, exist_ok=True)
        (out_root / cat / "test" / "good").mkdir(parents=True, exist_ok=True)
    return {"files": len(plan), "root": str(out_root), "mode": mode}
