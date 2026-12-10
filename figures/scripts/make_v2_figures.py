#!/usr/bin/env python3
"""Generate the six redrawn Thesis V2 figures (Chinese annotations, 300 dpi).

Outputs (all under thesis-v2-3090-20261129/, nothing else is written):
  assets/v2/fig6_2_fov_coverage.png
  assets/v2/fig6_4_case_grid_glue.png
  assets/v2/fig6_5_case_screw_scratch.png
  assets/v2/figC1_capacity.png
  assets/v2/figC2_fiveclass_ac.png
  assets/v2/figC3_case_cable_normal.png
  evidence/figures_v2_provenance.json

All numeric inputs are read from the frozen V1 / stage-7 evidence files and are
asserted against the values quoted in the figure specification before drawing.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

# --------------------------------------------------------------------------- #
# Paths (all read-only except V2 output dirs)
# --------------------------------------------------------------------------- #
ROOT = Path("/home/k/projects/exeriment/exeriment2")
V2 = ROOT / "thesis-v2-3090-20261129"
OUT = V2 / "assets/v2"
EVID = V2 / "evidence"
SCRIPT = Path(__file__).resolve()

REPRO_ROOT = Path("/home/k/projects/exeriment/exeriment1/repro")
DATA_ROOT = REPRO_ROOT / "data/m0_frozen_train_val"
MANIFEST_CSV = REPRO_ROOT / "artifacts/stage-c-migration/train_val_only_manifest.csv"

EXP_V1 = ROOT / "experiments-v1"
RETURNED = EXP_V1 / "cloud_one_session/returned_results"
A3_CSV = EXP_V1 / "E1_E2_independent_review/data/a3_per_image_full.csv"
FOV_SUMMARY = EXP_V1 / "E1_0_fov_analysis/summary.json"
TEVID = EXP_V1 / "final_gpu_batch/returned_results/stage7_unified_audit/thesis_evidence_v4/data"
CAPACITY_CSV = TEVID / "capacity_sensitivity_unified.csv"
FIVECLASS_CSV = TEVID / "fiveclass_ac_unified.csv"

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
DPI = 300
FIG_W = 7.0          # inches; printed at 16 cm this keeps ~8 pt effective text
BLUE = "#4c72b0"
ORANGE = "#dd8452"
GRAY_UNOBS = "#888888"

CHECKS: list[dict] = []


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check(check_id: str, ok: bool, detail: str) -> None:
    if not ok:
        raise AssertionError(f"[{check_id}] FAIL: {detail}")
    CHECKS.append({"id": check_id, "result": "PASS", "detail": detail})
    print(f"PASS  {check_id}: {detail}")


def setup_fonts() -> None:
    font_manager.fontManager.addfont(FONT_PATH)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["savefig.facecolor"] = "white"
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"


def save_figure(fig: plt.Figure, path: Path) -> dict:
    """Save at fixed DPI, flatten onto white RGB, return size/dpi/sha info."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figsize = [round(float(fig.get_figwidth()), 3), round(float(fig.get_figheight()), 3)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(path, dpi=DPI, facecolor="white", edgecolor="none", format="png")
        plt.close(fig)
    glyph_warnings = [str(w.message) for w in caught if "Glyph" in str(w.message)]
    if glyph_warnings:
        raise RuntimeError(f"missing glyphs while saving {path.name}: {glyph_warnings}")

    rgba = Image.open(path).convert("RGBA")
    canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    canvas.alpha_composite(rgba)
    rgb = canvas.convert("RGB")
    rgb.save(path, format="PNG", dpi=(DPI, DPI))

    with Image.open(path) as probe:
        width, height = probe.size
        dpi = probe.info.get("dpi", (0.0, 0.0))
        arr = np.asarray(probe.convert("RGB"))
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    check(
        f"white_background_{path.stem}",
        bool(np.all(corners == 255)),
        f"{path.name} 四角像素均为纯白 (255,255,255)",
    )
    return {
        "file": path.name,
        "path": str(path),
        "sha256": sha256_file(path),
        "width_px": int(width),
        "height_px": int(height),
        "dpi": [round(float(dpi[0]), 2), round(float(dpi[1]), 2)],
        "figsize_in": figsize,
    }


def strip_spines(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Figure 6.2 — centre-crop defect coverage
# --------------------------------------------------------------------------- #
FOV_EXPECTED = {
    # per-image mean coverage (%), pooled pixel coverage (%)
    "metal_nut": (99.18116431360183, 99.5910270014451),
    "screw": (98.03995777828729, 98.44124964223597),
    "cable": (99.86115361326154, 99.93982329353534),
    "transistor": (99.98711133748513, 99.95411843197286),
    "grid": (83.89683076031437, 89.48235937349243),
}


def make_fig6_2() -> dict:
    cats = ["metal_nut", "screw", "cable", "transistor", "grid"]
    summary = json.loads(FOV_SUMMARY.read_text(encoding="utf-8"))
    by_cat = {r["category"]: r for r in summary["by_category"]}
    mean = np.array([by_cat[c]["per_image_mean_orig_coverage"] * 100.0 for c in cats])
    pooled = np.array([by_cat[c]["pooled_orig_pixel_coverage"] * 100.0 for c in cats])

    for i, cat in enumerate(cats):
        exp_mean, exp_pool = FOV_EXPECTED[cat]
        check(
            f"fig6_2_mean_{cat}",
            abs(mean[i] - exp_mean) <= 1e-9,
            f"{cat} 单图均值覆盖率 {mean[i]:.10f} % == {exp_mean:.10f} %",
        )
        check(
            f"fig6_2_pooled_{cat}",
            abs(pooled[i] - exp_pool) <= 1e-9,
            f"{cat} 汇总像素覆盖率 {pooled[i]:.10f} % == {exp_pool:.10f} %",
        )

    fig, ax = plt.subplots(figsize=(FIG_W, 4.6), dpi=DPI, layout="constrained")
    x = np.arange(len(cats))
    width = 0.38
    ax.bar(x - width / 2, mean, width, color=BLUE, label="单图均值覆盖率 (%)")
    ax.bar(x + width / 2, pooled, width, color=ORANGE, label="汇总像素覆盖率 (%)")

    ax.set_xticks(x, cats, fontsize=10)
    ax.set_ylim(70, 103)
    ax.set_ylabel("中心裁剪缺陷覆盖率 (%)", fontsize=10.5)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    strip_spines(ax)
    ax.tick_params(axis="y", labelsize=9.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=9, frameon=False)
    info = save_figure(fig, OUT / "fig6_2_fov_coverage.png")
    info["data_sources"] = [str(FOV_SUMMARY)]
    info["key_values"] = {
        "axis_ylim": [70, 103],
        "category_order": cats,
        "per_image_mean_pct": {c: float(v) for c, v in zip(cats, mean)},
        "pooled_pixel_pct": {c: float(v) for c, v in zip(cats, pooled)},
        "legend": ["单图均值覆盖率 (%)", "汇总像素覆盖率 (%)"],
        "legend_placement": "figure-level, outside upper center, 2 columns",
        "bar_top_labels": "none (values live in the thesis text/table)",
    }
    return info


# --------------------------------------------------------------------------- #
# Shared 2x2 case-figure machinery (fig 6.4 / 6.5 / C3)
# --------------------------------------------------------------------------- #
CASES = [
    {
        "fig": "fig6_4_case_grid_glue.png",
        "cat": "grid",
        "image_id": "test/glue/008.png",
        "stage": RETURNED / "e1_1_pilot/grid",
        "prefix": "边缘样本",
        "subtitle": "边缘样本（中心覆盖 0%，GT=2384 px）",
        "colorbar": "原始异常响应（统一色标 [0.48, 1.56]）",
        "color_scale_raw": (0.4847034215927124, 1.5611915588378906),
        "scores": {"A": "1.3311", "B": "1.2965", "C": "1.8246"},
        "aps": {"A": "0.0023", "B": "0.6628", "C": "0.6519"},
    },
    {
        "fig": "fig6_5_case_screw_scratch.png",
        "cat": "screw",
        "image_id": "test/scratch_head/007.png",
        "stage": RETURNED / "e1_2_screw/screw",
        "prefix": "中心缺陷样本",
        "subtitle": "中心缺陷样本（中心覆盖 100%，GT=2707 px）",
        "colorbar": "原始异常响应（统一色标 [0.43, 2.22]）",
        "color_scale_raw": (0.427182137966156, 2.2190091609954834),
        "scores": {"A": "2.4856", "B": "1.9497", "C": "2.3969"},
        "aps": {"A": "0.7033", "B": "0.0464", "C": "0.2724"},
    },
    {
        "fig": "figC3_case_cable_normal.png",
        "cat": "cable",
        "image_id": "test/good/051.png",
        "stage": RETURNED / "e1_1_pilot/cable",
        "prefix": "方案 C 最高分正常样本",
        "subtitle": "方案 C 最高分正常样本（正常图，GT=0 px）",
        "colorbar": "原始异常响应（统一色标 [1.49, 3.57]）",
        "color_scale_raw": (1.4919548034667969, 3.56835675239563),
        "scores": {"A": "3.8913", "B": "3.3519", "C": "4.1224"},
        "aps": {"A": None, "B": None, "C": None},
    },
]


def load_manifest_index() -> dict:
    idx = {}
    for row in load_csv_rows(MANIFEST_CSV):
        idx[(row["category"], row["image"])] = row
    return idx


def load_a3_index() -> dict:
    idx = {}
    for row in load_csv_rows(A3_CSV):
        idx[(row["category"], row["id"])] = row
    return idx


def make_case_figure(cfg: dict, manifest: dict, a3: dict) -> dict:
    cat, image_id = cfg["cat"], cfg["image_id"]
    stage = cfg["stage"]
    manifest_row = manifest[(cat, image_id)]
    a3_row = a3[(cat, image_id)]

    preds = {
        arm: {p["id"]: p for p in json.loads((stage / f"arm_{arm}/predictions.json").read_text())}
        for arm in ("A", "B", "C")
    }
    maps = {
        arm: np.load(stage / f"arm_{arm}" / preds[arm][image_id]["full_map_file"]).astype(np.float32)
        for arm in ("A", "B", "C")
    }

    label = int(a3_row["label"])
    gt_px = int(a3_row["orig_gt_pixels"])
    check(
        f"{cfg['fig']}_label_manifest",
        int(manifest_row["label"]) == label,
        f"{cat}/{image_id} label 与 manifest 一致 (label={label})",
    )

    if label == 1:
        with Image.open(DATA_ROOT / cat / manifest_row["mask"]) as mask_im:
            gt = np.asarray(mask_im.convert("L")) > 0
        mask_path = str(DATA_ROOT / cat / manifest_row["mask"])
    else:
        gt = np.zeros((1024, 1024), dtype=bool)
        mask_path = None
    check(
        f"{cfg['fig']}_gt_pixels",
        int(gt.sum()) == gt_px,
        f"{cat}/{image_id} GT 像素 {int(gt.sum())} == a3 CSV {gt_px} px",
    )

    # --- scores / single-image full AP vs a3_per_image_full.csv -------------
    scores = {arm: float(preds[arm][image_id]["image_score"]) for arm in ("A", "B", "C")}
    aps = {}
    for arm in ("A", "B", "C"):
        csv_score = float(a3_row[f"image_score_{arm}"])
        check(
            f"{cfg['fig']}_score_{arm}",
            abs(scores[arm] - csv_score) <= 1e-9,
            f"{cat}/{image_id} 方案 {arm} 得分 {scores[arm]:.10f} == a3 CSV {csv_score:.10f}",
        )
        raw_ap = a3_row[f"full_pixel_ap_{arm}"]
        aps[arm] = None if raw_ap in ("", None) else float(raw_ap)

    for arm in ("A", "B", "C"):
        if cfg["aps"][arm] is None:
            check(
                f"{cfg['fig']}_fullap_{arm}",
                aps[arm] is None,
                f"{cat}/{image_id} 方案 {arm} 为正常图, a3 CSV full Pixel AP 为空 -> 显示 —",
            )
        else:
            got = f"{aps[arm]:.4f}"
            check(
                f"{cfg['fig']}_fullap_{arm}",
                got == cfg["aps"][arm],
                f"{cat}/{image_id} 方案 {arm} 单图 Full AP {aps[arm]:.10f} -> {got} == 规格 {cfg['aps'][arm]}",
            )
            check(
                f"{cfg['fig']}_score_fmt_{arm}",
                f"{scores[arm]:.4f}" == cfg["scores"][arm],
                f"{cat}/{image_id} 方案 {arm} 得分显示 {scores[arm]:.4f} == 规格 {cfg['scores'][arm]}",
            )

    # --- fixed colour scale from observed values (A finite, B, C pooled) ----
    mA, mB, mC = maps["A"], maps["B"], maps["C"]
    observed = np.concatenate([mA[np.isfinite(mA)].ravel(), mB.ravel(), mC.ravel()])
    vmin = float(np.quantile(observed, 0.01))
    vmax = float(np.max(observed))
    colorbar_label = f"原始异常响应（统一色标 [{vmin:.2f}, {vmax:.2f}]）"
    exp_vmin, exp_vmax = cfg["color_scale_raw"]
    check(
        f"{cfg['fig']}_color_scale_raw",
        abs(vmin - exp_vmin) <= 1e-9 and abs(vmax - exp_vmax) <= 1e-9,
        f"{cat}/{image_id} 统一固定色标 raw vmin={vmin!r} vmax={vmax!r} == 约 {exp_vmin!r}/{exp_vmax!r}",
    )
    check(
        f"{cfg['fig']}_colorbar_label",
        colorbar_label == cfg["colorbar"],
        f"{cat}/{image_id} colorbar 文本 '{colorbar_label}' == 规格",
    )

    # --- subtitle -----------------------------------------------------------
    cov_raw = a3_row["center_coverage_ratio"]
    cov = None if cov_raw in ("", None) else float(cov_raw)
    if cov is None:
        subtitle = f"{cfg['prefix']}（正常图，GT={gt_px} px）"
    else:
        subtitle = f"{cfg['prefix']}（中心覆盖 {cov:.0%}，GT={gt_px} px）"
    check(
        f"{cfg['fig']}_subtitle",
        subtitle == cfg["subtitle"],
        f"{cat}/{image_id} 面板(a)第二行 '{subtitle}' == 规格",
    )

    # --- draw ---------------------------------------------------------------
    # Manual, exact layout: four identical square panels, wspace = 6 % of the
    # panel edge, the inter-row band is exactly the two-line title strip and the
    # shared colourbar spans both rows on the right.
    width_in = 7.7
    margin_left, margin_right = 0.05, 0.06
    cb_gap, cb_w, cb_right_strip = 0.10, 0.14, 0.62
    panel_in = (width_in - margin_left - margin_right - cb_gap - cb_w - cb_right_strip) / 2.06
    col_gap_in = 0.06 * panel_in
    title_top_in, title_mid_in, bottom_in = 0.38, 0.33, 0.05
    height_in = title_top_in + 2.0 * panel_in + title_mid_in + bottom_in

    fig = plt.figure(figsize=(width_in, height_in), dpi=DPI)
    pw, ph = panel_in / width_in, panel_in / height_in
    x_left = margin_left / width_in
    x_right = (margin_left + panel_in + col_gap_in) / width_in
    y_bottom = bottom_in / height_in
    y_top = (bottom_in + panel_in + title_mid_in) / height_in
    ax_a = fig.add_axes([x_left, y_top, pw, ph])
    ax_b = fig.add_axes([x_right, y_top, pw, ph])
    ax_c = fig.add_axes([x_left, y_bottom, pw, ph])
    ax_d = fig.add_axes([x_right, y_bottom, pw, ph])
    cax = fig.add_axes(
        [
            (margin_left + 2.0 * panel_in + col_gap_in + cb_gap) / width_in,
            y_bottom,
            cb_w / width_in,
            (2.0 * panel_in + title_mid_in) / height_in,
        ]
    )

    rgb = np.asarray(Image.open(DATA_ROOT / cat / manifest_row["image"]).convert("RGB"))
    ax_a.imshow(rgb, interpolation="nearest")
    ax_a.add_patch(
        patches.Rectangle((64, 64), 896, 896, linewidth=1.3, edgecolor="cyan", facecolor="none", linestyle="--")
    )
    if gt.any() and not gt.all():
        ax_a.contour(gt.astype(np.float32), levels=[0.5], colors=["red"], linewidths=1.1)
    ax_a.set_title(f"{cat}/{image_id}\n{subtitle}", fontsize=8.6, pad=3, linespacing=1.12)
    ax_a.axis("off")

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad(color=GRAY_UNOBS)

    im_handle = None
    for ax, arm in ((ax_b, "A"), (ax_c, "B"), (ax_d, "C")):
        masked = np.ma.masked_invalid(maps[arm])
        im_handle = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        if gt.any() and not gt.all():
            ax.contour(gt.astype(np.float32), levels=[0.5], colors=["lime"], linewidths=1.0)
        ax.add_patch(
            patches.Rectangle((64, 64), 896, 896, linewidth=0.9, edgecolor="cyan", facecolor="none", linestyle=":")
        )
        ap_text = "—" if aps[arm] is None else f"{aps[arm]:.4f}"
        ax.set_title(
            f"方案 {arm}\n得分={scores[arm]:.4f} | 单图 Full AP={ap_text}",
            fontsize=8.6,
            pad=3,
            linespacing=1.12,
        )
        ax.axis("off")

    for ax, lab in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)"), (ax_d, "(d)")):
        ax.text(
            0.02,
            0.975,
            lab,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=10.5,
            fontweight="bold",
            color="black",
            zorder=20,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88),
        )

    cb = fig.colorbar(im_handle, cax=cax)
    cb.set_label(colorbar_label, fontsize=9, labelpad=10)
    cb.ax.tick_params(labelsize=8)

    info = save_figure(fig, OUT / cfg["fig"])
    info["data_sources"] = [
        str(DATA_ROOT / cat / manifest_row["image"]),
        *([mask_path] if mask_path else []),
        str(MANIFEST_CSV),
        str(A3_CSV),
        *[str(stage / f"arm_{arm}/predictions.json") for arm in ("A", "B", "C")],
        *[str(stage / f"arm_{arm}" / preds[arm][image_id]["full_map_file"]) for arm in ("A", "B", "C")],
    ]
    info["key_values"] = {
        "category": cat,
        "image_id": image_id,
        "label": label,
        "gt_pixels": gt_px,
        "center_coverage": cov,
        "color_scale": [vmin, vmax],
        "colorbar_label": colorbar_label,
        "panel_a_subtitle": subtitle,
        "arms": {
            arm: {
                "score": scores[arm],
                "full_pixel_ap": aps[arm],
                "display_score": f"{scores[arm]:.4f}",
                "display_full_ap": "—" if aps[arm] is None else f"{aps[arm]:.4f}",
            }
            for arm in ("A", "B", "C")
        },
        "layout": {
            "panel_edge_px": int(round(panel_in * DPI)),
            "wspace_ratio": 0.06,
            "shared_colorbar_spans_both_rows": True,
            "colorbar_label_fontsize": 9,
            "colorbar_labelpad": 10,
        },
    }
    return info


# --------------------------------------------------------------------------- #
# Figure C1 — capacity comparison
# --------------------------------------------------------------------------- #
CAPACITY_EXPECTED = {
    ("grid", "C_cap_MA_1x"): (0.35734318798869497, 0.12586021423339844, 97.75553849712014),
    ("grid", "C_ratio_10pct_4x"): (0.36243819920224163, 0.25966453552246094, 271.405088277068),
    ("cable", "C_cap_MA_1x"): (0.7012035220327745, 0.00440216064453125, 81.27479869499803),
    ("cable", "C_ratio_10pct_4x"): (0.6963386873039218, -0.19199371337890625, 206.83830131497234),
    ("screw", "C_cap_MA_1x"): (0.45504867041846064, -0.7524900436401367, 134.84724839404225),
    ("screw", "C_ratio_10pct_4x"): (0.4548830466881116, -0.6382532119750977, 388.4554572519846),
}


def make_figC1() -> dict:
    rows = {}
    for row in load_csv_rows(CAPACITY_CSV):
        rows[(row["category"], row["capacity"])] = {
            "full_pixel_ap": float(row["full_pixel_ap"]),
            "margin": float(row["margin"]),
            "build_seconds": float(row["build_seconds"]),
            "arm": row["arm"],
            "bank_vectors": int(row["bank_vectors"]),
        }
    for key, expected in CAPACITY_EXPECTED.items():
        for field, exp_value in zip(("full_pixel_ap", "margin", "build_seconds"), expected):
            got = rows[key][field]
            check(
                f"figC1_{key[0]}_{key[1]}_{field}",
                abs(got - exp_value) <= 1e-9,
                f"{key[0]}/{key[1]} {field} {got!r} == CSV {exp_value!r} (|diff| <= 1e-9)",
            )

    cats = ["grid", "cable", "screw"]
    series = [
        ("C_cap_MA_1x", "1× 等容量", BLUE),
        ("C_ratio_10pct_4x", "约 4× 固定比例（10%）", ORANGE),
    ]
    panels = [
        dict(label="(a)", ylabel="全图 Pixel AP", key="full_pixel_ap", ylim=(0.0, 0.78)),
        dict(label="(b)", ylabel="正常-异常分数间隔（Margin）", key="margin", ylim=(-0.95, 0.42)),
        dict(label="(c)", ylabel="建库时间（s）", key="build_seconds", ylim=(0.0, 430.0)),
    ]

    fig = plt.figure(figsize=(FIG_W, 6.2), dpi=DPI, layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]

    for ax, panel in zip(axes, panels):
        x = np.arange(len(cats))
        width = 0.36
        for i, (cap, label, color) in enumerate(series):
            vals = np.array([rows[(cat, cap)][panel["key"]] for cat in cats])
            ax.bar(x + (i - 0.5) * width, vals, width, color=color, label=label, edgecolor="none")
        ax.set_xticks(x, cats, fontsize=9.5)
        ax.set_ylim(*panel["ylim"])
        ax.set_ylabel(panel["ylabel"], fontsize=9.5)
        ax.set_title(panel["label"], loc="left", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        strip_spines(ax)
        ax.tick_params(axis="y", labelsize=9)
        if panel["key"] == "margin":
            ax.axhline(0.0, color="#333333", linewidth=0.8, alpha=0.8, zorder=3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=9, frameon=False)
    info = save_figure(fig, OUT / "figC1_capacity.png")
    info["data_sources"] = [str(CAPACITY_CSV)]
    info["key_values"] = {
        "category_order": cats,
        "panel_ylabels": {panel["label"]: panel["ylabel"] for panel in panels},
        "series": [{"capacity": cap, "label": label, "arm": rows[(cats[0], cap)]["arm"]}
                   for cap, label, _ in series],
        "legend_placement": "figure-level, outside upper center, 2 columns",
        "bar_top_labels": "none (values live in the thesis text/table)",
        "rows": [
            {
                "category": cat,
                "capacity": cap,
                "full_pixel_ap": rows[(cat, cap)]["full_pixel_ap"],
                "margin": rows[(cat, cap)]["margin"],
                "build_seconds": rows[(cat, cap)]["build_seconds"],
                "bank_vectors": rows[(cat, cap)]["bank_vectors"],
            }
            for cat in cats for cap, _, _ in series
        ],
    }
    return info


# --------------------------------------------------------------------------- #
# Figure C2 — five-class Arm A vs Arm C
# --------------------------------------------------------------------------- #
FIVECLASS_EXPECTED = {
    ("cable", "A"): (1.0, 0.7043103530812852, 0.9395273420152558),
    ("cable", "C"): (0.9999999999999999, 0.7012035220327745, 0.9371783850261922),
    ("grid", "A"): (0.9411764705882353, 0.3135338130793003, 0.8079523963437129),
    ("grid", "C"): (1.0, 0.35734318798869497, 0.9484817523221625),
    ("metal_nut", "A"): (1.0, 0.8873403012976985, 0.9490517636894071),
    ("metal_nut", "C"): (0.9950738916256159, 0.8928183756434367, 0.9539816978513072),
    ("screw", "A"): (0.9583333333333334, 0.46583792523039885, 0.9664041098501766),
    ("screw", "C"): (0.9652777777777778, 0.45504867041846064, 0.9831779648200969),
    ("transistor", "A"): (1.0, 0.7322749141408842, 0.9476652589054961),
    ("transistor", "C"): (1.0, 0.7150265377180555, 0.9190193363521408),
}


def make_figC2() -> dict:
    cats = ["cable", "grid", "metal_nut", "screw", "transistor"]
    rows = {}
    for row in load_csv_rows(FIVECLASS_CSV):
        rows[(row["category"], row["arm"])] = {
            "image_auroc": float(row["image_auroc"]),
            "full_pixel_ap": float(row["full_pixel_ap"]),
            "full_aupro_30": float(row["full_aupro_30"]),
            "bank_vectors": int(row["bank_vectors"]),
        }
    for key, expected in FIVECLASS_EXPECTED.items():
        for field, exp_value in zip(("image_auroc", "full_pixel_ap", "full_aupro_30"), expected):
            got = rows[key][field]
            check(
                f"figC2_{key[0]}_{key[1]}_{field}",
                abs(got - exp_value) <= 1e-9,
                f"{key[0]}/方案 {key[1]} {field} {got!r} == CSV {exp_value!r} (|diff| <= 1e-9)",
            )

    series = [("A", "方案 A（224 中心裁剪）", BLUE), ("C", "方案 C（256 重叠四窗口）", ORANGE)]
    panels = [
        dict(label="(a)", ylabel="图像 AUROC", key="image_auroc", ylim=(0.80, 1.03)),
        dict(label="(b)", ylabel="全图 Pixel AP", key="full_pixel_ap", ylim=(0.0, 0.92)),
        dict(label="(c)", ylabel="全图 AU-PRO@0.30", key="full_aupro_30", ylim=(0.0, 1.05)),
    ]

    fig = plt.figure(figsize=(FIG_W, 6.2), dpi=DPI, layout="constrained")
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1])
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[1, 1:3])]

    for ax, panel in zip(axes, panels):
        x = np.arange(len(cats))
        width = 0.34
        for i, (arm, label, color) in enumerate(series):
            vals = np.array([rows[(cat, arm)][panel["key"]] for cat in cats])
            ax.bar(x + (i - 0.5) * width, vals, width, color=color, label=label, edgecolor="none")
        ax.set_xticks(x, cats, fontsize=8.6)
        ax.set_ylim(*panel["ylim"])
        ax.set_ylabel(panel["ylabel"], fontsize=9.5)
        ax.set_title(panel["label"], loc="left", fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        strip_spines(ax)
        ax.tick_params(axis="y", labelsize=9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=9, frameon=False)
    info = save_figure(fig, OUT / "figC2_fiveclass_ac.png")
    info["data_sources"] = [str(FIVECLASS_CSV)]
    info["key_values"] = {
        "category_order": cats,
        "panel_ylabels": {panel["label"]: panel["ylabel"] for panel in panels},
        "series": [{"arm": arm, "label": label} for arm, label, _ in series],
        "legend_placement": "figure-level, outside upper center, 2 columns",
        "bar_top_labels": "none (values live in the thesis text/table)",
        "rows": [
            {
                "category": cat,
                "arm": arm,
                "image_auroc": rows[(cat, arm)]["image_auroc"],
                "full_pixel_ap": rows[(cat, arm)]["full_pixel_ap"],
                "full_aupro_30": rows[(cat, arm)]["full_aupro_30"],
                "bank_vectors": rows[(cat, arm)]["bank_vectors"],
            }
            for cat in cats for arm, _, _ in series
        ],
    }
    return info


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    setup_fonts()
    OUT.mkdir(parents=True, exist_ok=True)
    EVID.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest_index()
    a3 = load_a3_index()

    figures = []
    figures.append(make_fig6_2())
    for cfg in CASES:
        figures.append(make_case_figure(cfg, manifest, a3))
    figures.append(make_figC1())
    figures.append(make_figC2())

    # --- global output checks: existence, size, dpi, long edge --------------
    case_figure_names = {cfg["fig"] for cfg in CASES}
    expected_sizes = {info["file"]: (info["width_px"], info["height_px"]) for info in figures}
    for info in figures:
        path = OUT / info["file"]
        check(f"exists_{info['file']}", path.exists(), f"{path} 存在")
        with Image.open(path) as im:
            width, height = im.size
            dpi = im.info.get("dpi", (0.0, 0.0))
            edge_pixels = np.asarray(im.convert("RGB"))
        check(
            f"size_{info['file']}",
            (width, height) == expected_sizes[info["file"]],
            f"{info['file']} 像素尺寸 {width}x{height} px",
        )
        check(
            f"long_edge_{info['file']}",
            max(width, height) >= 1800,
            f"{info['file']} 长边 {max(width, height)} px >= 1800 px",
        )
        if info["file"] in case_figure_names:
            check(
                f"case_width_{info['file']}",
                width >= 2200,
                f"{info['file']} 输出宽度 {width} px >= 2200 px",
            )
        check(
            f"dpi_{info['file']}",
            abs(float(dpi[0]) - DPI) < 1.0 and abs(float(dpi[1]) - DPI) < 1.0,
            f"{info['file']} DPI 元数据 {float(dpi[0]):.2f} x {float(dpi[1]):.2f}",
        )
        check(
            f"rgb_{info['file']}",
            Image.open(path).mode == "RGB",
            f"{info['file']} 保存为白底 RGB PNG",
        )
        check(
            f"right_edge_white_{info['file']}",
            bool(np.all(edge_pixels[:, -2:] == 255)),
            f"{info['file']} 右缘无截断（最右 2 列像素全白）",
        )
        check(
            f"top_edge_white_{info['file']}",
            bool(np.all(edge_pixels[:2, :] == 255)),
            f"{info['file']} 上缘无截断（最上 2 行像素全白）",
        )

    provenance = {
        "schema": "thesis-v2-figures-provenance-v1",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator_script": str(SCRIPT),
        "output_dir": str(OUT),
        "dpi": DPI,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "pillow": Image.__version__,
            "font": FONT_PATH,
        },
        "figures": figures,
        "verification": {
            "result": "PASS",
            "check_count": len(CHECKS),
            "checks": CHECKS,
        },
    }
    prov_path = EVID / "figures_v2_provenance.json"
    prov_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {prov_path}")
    for info in figures:
        print(f"  {info['file']}: {info['width_px']}x{info['height_px']} px, "
              f"{info['dpi'][0]:.2f} dpi, sha256={info['sha256'][:16]}...")
    print(f"\nALL {len(CHECKS)} CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
