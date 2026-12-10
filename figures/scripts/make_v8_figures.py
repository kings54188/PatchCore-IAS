#!/usr/bin/env python3
"""Generate all V8 publication-grade figures & composite UI screenshots directly from raw JSON/CSV data.

Unified low-saturation academic palette:
  Steel Blue  : #4C72B0 (edge #2F4878)
  Warm Orange : #DD8452 (edge #8C4B24)
  Sage Green  : #55A868 (edge #2F6E3E)
  Brick Red   : #C44E52 (edge #822E31)
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/home/k/projects/exeriment/论文正式版初稿/build/assets/v8")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_1204 = Path("/home/k/projects/exeriment/论文补强实验_20261204/data")
SHOTS_1204 = Path("/home/k/projects/exeriment/论文补强实验_20261204/screenshots")
EXP3_CORESET_JSON = Path("/home/k/projects/exeriment/论文补强实验_20261201/data/gpu_3090/exp3_coreset_seeds/exp3_report.json")
FEWSHOT_CSV = Path("/home/k/projects/exeriment/exeriment2/author-review-support-20261126/data/formal/fewshot-comparison.csv")

C_BLUE = "#4C72B0"
C_BLUE_EDGE = "#2F4878"
C_ORANGE = "#DD8452"
C_ORANGE_EDGE = "#8C4B24"
C_GREEN = "#55A868"
C_GREEN_EDGE = "#2F6E3E"
C_RED = "#C44E52"
C_RED_EDGE = "#822E31"
C_GRAY = "#7A828E"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#D4D9E0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, alpha=0.75, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 1. Redraw Fig 5.1: Full-shot 3-model comparison (unified academic palette)
# ---------------------------------------------------------------------------
def draw_fig5_1():
    # Exact verified V7 macro-5 values (182 dev, D1 crop224)
    metrics = ["图像 AUROC\n(五类宏平均)", "D1 汇总 Pixel AP\n(五类宏平均)", "D1 AU-PRO@0.30\n(五类宏平均)"]
    pc = [0.9799, 0.6289, 0.9425]
    ad = [0.9798, 0.5719, 0.9021]
    ef = [0.9577, 0.5797, 0.8120]

    # Also include 4-class (excl. grid) Image AUROC in subplot (a) or cleanly show 3 metric panels
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.8), dpi=300)
    models = ["PatchCore", "AnomalyDINO", "EfficientAD-S"]
    colors = [C_BLUE, C_ORANGE, C_GREEN]
    edges = [C_BLUE_EDGE, C_ORANGE_EDGE, C_GREEN_EDGE]
    panel_data = [
        ("(a) 图像 AUROC（五类宏平均）", [pc[0], ad[0], ef[0]], (0.90, 1.008)),
        ("(b) D1 汇总 Pixel AP（五类宏平均）", [pc[1], ad[1], ef[1]], (0.45, 0.685)),
        ("(c) D1 AU-PRO@0.30（五类宏平均）", [pc[2], ad[2], ef[2]], (0.72, 0.995)),
    ]

    x = np.arange(3)
    for ax, (title, vals, ylim) in zip(axes, panel_data):
        style_ax(ax, "y")
        bars = ax.bar(x, vals, width=0.56, color=colors, edgecolor=edges, linewidth=0.9, zorder=3)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                v + (ylim[1] - ylim[0]) * 0.022,
                f"{v:.4f}",
                ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#1F2937",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8.8, rotation=8)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.2, pad=8, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8.8)

    axes[0].set_ylabel("指标得分", fontsize=9.8)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=e, linewidth=0.9, label=m)
        for c, e, m in zip(colors, edges, models)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_1_fullshot_models.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 2. Redraw Fig 5.2: Few-shot (1-shot / 4-shot) comparison from fewshot-comparison.csv
# ---------------------------------------------------------------------------
def draw_fig5_2():
    rows = {}
    with FEWSHOT_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "macro_five":
                rows[(r["model"], int(r["shot"]))] = r

    shots = [1, 4]
    x = np.array([0, 1], dtype=float)
    specs = [
        ("(a) 图像 AUROC", "image_auroc_mean", "image_auroc_std", (0.60, 1.02)),
        ("(b) D1 汇总 Pixel AP", "pixel_ap_mean", "pixel_ap_std", (0.25, 0.60)),
        ("(c) D1 AU-PRO@0.30", "aupro_30_mean", "aupro_30_std", (0.48, 0.95)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.85), dpi=300)
    for ax, (title, mk, sk, ylim) in zip(axes, specs):
        style_ax(ax, "y")
        pc_m = [float(rows[("PatchCore", s)][mk]) for s in shots]
        pc_s = [float(rows[("PatchCore", s)][sk]) for s in shots]
        ad_m = [float(rows[("AnomalyDINO", s)][mk]) for s in shots]
        ad_s = [float(rows[("AnomalyDINO", s)][sk]) for s in shots]

        ax.errorbar(
            x - 0.04, pc_m, yerr=pc_s, fmt="-o", color=C_BLUE, markerfacecolor=C_BLUE,
            markeredgecolor=C_BLUE_EDGE, markersize=6.5, linewidth=2.0, capsize=4, capthick=1.1,
            label="PatchCore", zorder=4,
        )
        ax.errorbar(
            x + 0.04, ad_m, yerr=ad_s, fmt="--s", color=C_ORANGE, markerfacecolor="white",
            markeredgecolor=C_ORANGE_EDGE, markeredgewidth=1.6, markersize=6.5, linewidth=2.0,
            capsize=4, capthick=1.1, label="AnomalyDINO", zorder=4,
        )

        span = ylim[1] - ylim[0]
        for xi, vm, vs in zip(x - 0.04, pc_m, pc_s):
            ax.text(xi, vm - vs - span * 0.045, f"{vm:.4f}", ha="center", va="top",
                    fontsize=8.6, fontweight="bold", color=C_BLUE_EDGE)
        for xi, vm, vs in zip(x + 0.04, ad_m, ad_s):
            ax.text(xi, vm + vs + span * 0.032, f"{vm:.4f}", ha="center", va="bottom",
                    fontsize=8.6, fontweight="bold", color=C_ORANGE_EDGE)

        ax.set_xticks(x)
        ax.set_xticklabels(["1-shot", "4-shot"], fontsize=9.5)
        ax.set_xlim(-0.42, 1.42)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10.2, pad=8, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8.8)

    axes[0].set_ylabel("五类宏平均得分（均值 ± 标准差）", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_2_fewshot_models.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 3. NEW Fig 5.4 (replaces Table 5.4): Dual-axis coreset ratio line chart (3-seed)
# ---------------------------------------------------------------------------
def draw_fig5_4_coreset():
    raw = json.loads(EXP3_CORESET_JSON.read_text(encoding="utf-8"))
    by_cr = {(r["category"], r["ratio_label"]): r for r in raw["summary"]}
    ratios = ["5%", "10%", "20%"]
    x = np.arange(3)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.05), dpi=300)
    cat_specs = [
        ("grid", "(a) 网格类（grid，候选池 206,976 条）", (0.315, 0.378), (1.4, 6.8)),
        ("screw", "(b) 螺钉类（screw，候选池 250,880 条）", (0.450, 0.483), (1.4, 7.8)),
    ]

    for ax, (cat, title, ylim_l, ylim_r) in zip(axes, cat_specs):
        ax.spines["top"].set_visible(False)
        ax.grid(axis="y", alpha=0.65, zorder=0)
        ax.set_axisbelow(True)

        ap_m = [by_cr[(cat, rk)]["d1_pixel_ap_mean"] for rk in ratios]
        ap_s = [by_cr[(cat, rk)]["d1_pixel_ap_std"] for rk in ratios]
        ret_m = [by_cr[(cat, rk)]["retrieval_mean_ms_mean"] for rk in ratios]
        ret_s = [by_cr[(cat, rk)]["retrieval_mean_ms_std"] for rk in ratios]

        # Highlight 10% elbow band
        ax.axvspan(0.72, 1.28, color="#EEF4FC", alpha=0.85, zorder=0)
        ax.axvline(1.0, color=C_BLUE, linestyle=":", linewidth=1.0, alpha=0.7, zorder=1)

        l1 = ax.errorbar(
            x, ap_m, yerr=ap_s, fmt="-o", color=C_BLUE, markerfacecolor=C_BLUE,
            markeredgecolor=C_BLUE_EDGE, markersize=6.5, linewidth=2.1, capsize=4, capthick=1.1,
            label="D1 Pixel AP（左轴，3 种子均值±标准差）", zorder=4,
        )
        ax.set_ylabel("D1 汇总 Pixel AP", color=C_BLUE_EDGE, fontsize=9.6, fontweight="bold")
        ax.tick_params(axis="y", labelcolor=C_BLUE_EDGE, labelsize=8.8)
        ax.set_ylim(*ylim_l)

        span_l = ylim_l[1] - ylim_l[0]
        for idx_x, (xi, vm, vs) in enumerate(zip(x, ap_m, ap_s)):
            if idx_x == 2:
                ax.text(xi, vm - vs - span_l * 0.045, f"{vm:.4f}", ha="center", va="top",
                        fontsize=8.6, fontweight="bold", color=C_BLUE_EDGE)
            else:
                ax.text(xi, vm + vs + span_l * 0.045, f"{vm:.4f}", ha="center", va="bottom",
                        fontsize=8.6, fontweight="bold", color=C_BLUE_EDGE)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color(C_ORANGE_EDGE)
        l2 = ax2.errorbar(
            x, ret_m, yerr=ret_s, fmt="--s", color=C_ORANGE, markerfacecolor="white",
            markeredgecolor=C_ORANGE_EDGE, markeredgewidth=1.6, markersize=6.2, linewidth=2.0,
            capsize=3.5, capthick=1.0, label="GPU 检索均值耗时（右轴，ms/图）", zorder=3,
        )
        ax2.set_ylabel("FAISS 检索耗时（ms/图）", color=C_ORANGE_EDGE, fontsize=9.6, fontweight="bold")
        ax2.tick_params(axis="y", labelcolor=C_ORANGE_EDGE, labelsize=8.8)
        ax2.set_ylim(*ylim_r)

        span_r = ylim_r[1] - ylim_r[0]
        for idx_x, (xi, vm, vs) in enumerate(zip(x, ret_m, ret_s)):
            if idx_x == 2:
                ax2.text(xi, vm + vs + span_r * 0.055, f"{vm:.2f} ms", ha="center", va="bottom",
                         fontsize=8.4, fontweight="bold", color=C_ORANGE_EDGE)
            else:
                ax2.text(xi + 0.04, vm - vs - span_r * 0.055, f"{vm:.2f} ms", ha="center", va="top",
                         fontsize=8.4, fontweight="bold", color=C_ORANGE_EDGE)

        ax.text(1.0, ylim_l[0] + span_l * 0.06, "10% 折中拐点", ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=C_BLUE_EDGE,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_BLUE, linewidth=0.8))

        ax.set_xticks(x)
        ax.set_xticklabels(ratios, fontsize=9.5)
        ax.set_xlabel("核心集保留比例", fontsize=9.5)
        ax.set_xlim(-0.35, 2.35)
        ax.set_title(title, fontsize=10.2, pad=8, fontweight="bold")

    handles = [l1, l2]
    labels = ["D1 Pixel AP（左轴，3 种子均值±标准差）", "FAISS 检索均值耗时（右轴，ms/图）"]
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.4, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_4_coreset_dual_axis.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 4. NEW Fig 5.6: ONNX Runtime vs PyTorch CPU speedup & online dual-mode latency
# ---------------------------------------------------------------------------
def draw_fig5_6_onnx_speedup():
    onnx_d = json.loads((DATA_1204 / "exp_a_onnx_parity.json").read_text(encoding="utf-8"))
    http_d = json.loads((DATA_1204 / "exp1_online_dual_mode_http.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # (a) Five-class single-window inference PyTorch vs ONNX
    style_ax(ax1, "y")
    res = onnx_d["results"]
    cats = [r["category"] for r in res]
    pt_ms = [r["pytorch_mean_ms"] for r in res]
    ort_ms = [r["onnx_mean_ms"] for r in res]
    spds = [r["speedup_x"] for r in res]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, pt_ms, width=w, color=C_BLUE, edgecolor=C_BLUE_EDGE, linewidth=0.9, label="PyTorch (CPU)", zorder=3)
    b2 = ax1.bar(x + w / 2, ort_ms, width=w, color=C_ORANGE, edgecolor=C_ORANGE_EDGE, linewidth=0.9, label="ONNX Runtime (CPU)", zorder=3)

    for bi, v in zip(b1, pt_ms):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_BLUE_EDGE)
    for bi, v, sp in zip(b2, ort_ms, spds):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_ORANGE_EDGE, fontweight="bold")
        ax1.text(bi.get_x() + bi.get_width() / 2, v * 0.5, f"{sp:.2f}×", ha="center", va="center",
                 fontsize=8.2, fontweight="bold", color="white")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.0, rotation=10)
    ax1.set_ylabel("单图推理均值耗时（ms）", fontsize=9.5)
    ax1.set_ylim(0, 680)
    ax1.set_title(r"(a) 五类代表样本推理耗时与加速比（误差 $\leq 7.63\times 10^{-6}$）", fontsize=9.6, pad=8, fontweight="bold")

    # (b) Online HTTP dual-mode latency (center224 vs four_window_agg2)
    style_ax(ax2, "y")
    groups = ["标准模式\n模型预测", "标准模式\nHTTP端到端", "边缘复核\n模型预测", "边缘复核\nHTTP端到端"]
    pt_vals = [
        http_d["backends"]["pytorch"]["modes"]["center224"]["inference_mean_ms"],
        http_d["backends"]["pytorch"]["modes"]["center224"]["http_e2e_mean_ms"],
        http_d["backends"]["pytorch"]["modes"]["four_window_agg2"]["inference_mean_ms"],
        http_d["backends"]["pytorch"]["modes"]["four_window_agg2"]["http_e2e_mean_ms"],
    ]
    ort_vals = [
        http_d["backends"]["onnx"]["modes"]["center224"]["inference_mean_ms"],
        http_d["backends"]["onnx"]["modes"]["center224"]["http_e2e_mean_ms"],
        http_d["backends"]["onnx"]["modes"]["four_window_agg2"]["inference_mean_ms"],
        http_d["backends"]["onnx"]["modes"]["four_window_agg2"]["http_e2e_mean_ms"],
    ]
    x2 = np.arange(len(groups))
    b3 = ax2.bar(x2 - w / 2, pt_vals, width=w, color=C_BLUE, edgecolor=C_BLUE_EDGE, linewidth=0.9, zorder=3)
    b4 = ax2.bar(x2 + w / 2, ort_vals, width=w, color=C_ORANGE, edgecolor=C_ORANGE_EDGE, linewidth=0.9, zorder=3)

    for bi, v in zip(b3, pt_vals):
        ax2.text(bi.get_x() + bi.get_width() / 2, v + 32, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, color=C_BLUE_EDGE)
    for bi, v, pv in zip(b4, ort_vals, pt_vals):
        ax2.text(bi.get_x() + bi.get_width() / 2, v + 32, f"{v:.0f}", ha="center", va="bottom", fontsize=8.0, color=C_ORANGE_EDGE, fontweight="bold")
        diff_ms = pv - v
        if diff_ms > 200:
            ax2.text(bi.get_x() + bi.get_width() / 2, v * 0.50, f"−{diff_ms:.0f}\nms", ha="center", va="center",
                     fontsize=7.6, fontweight="bold", color="white", linespacing=1.15)

    ax2.axvline(1.5, color="#9AA3AE", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=8.5)
    ax2.set_ylabel("在线服务实测均值耗时（ms）", fontsize=9.5)
    ax2.set_ylim(0, 2750)
    ax2.set_title("(b) 在线 Web 服务双模式预测与 HTTP 端到端耗时", fontsize=9.8, pad=8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_6_onnx_dual_mode.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 5. UPDATED Fig 5.8 (replaces old Fig 5.6): SQLite delete vs WAL concurrent comparison
# ---------------------------------------------------------------------------
def draw_fig5_8_wal_storage():
    d = json.loads((DATA_1204 / "exp2_sqlite_wal_vs_delete.json").read_text(encoding="utf-8"))
    cmp_def = d["comparison_vs_delete"]["default_busy5s_1W_2R"]
    cmp_fine = d["comparison_vs_delete"]["fine_1W_2R"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)

    # (a) Write total & write-lock hold (default 5s 1W+2R)
    style_ax(ax1, "y")
    labels_a = ["单条总写入均值\n(delete)", "单条总写入均值\n(WAL)", "写锁持有均值\n(delete)", "写锁持有均值\n(WAL)"]
    sep_a = [
        cmp_def["A_separate"]["delete_write_total_mean_ms"],
        cmp_def["A_separate"]["wal_write_total_mean_ms"],
        cmp_def["A_separate"]["delete_write_lock_hold_mean_ms"],
        cmp_def["A_separate"]["wal_write_lock_hold_mean_ms"],
    ]
    blob_a = [
        cmp_def["B_blob"]["delete_write_total_mean_ms"],
        cmp_def["B_blob"]["wal_write_total_mean_ms"],
        cmp_def["B_blob"]["delete_write_lock_hold_mean_ms"],
        cmp_def["B_blob"]["wal_write_lock_hold_mean_ms"],
    ]
    x = np.arange(4)
    w = 0.36
    b1 = ax1.bar(x - w / 2, sep_a, width=w, color=C_BLUE, edgecolor=C_BLUE_EDGE, linewidth=0.9, label="分离存储 (SQLite+4PNG)", zorder=3)
    b2 = ax1.bar(x + w / 2, blob_a, width=w, color=C_ORANGE, edgecolor=C_ORANGE_EDGE, linewidth=0.9, label="SQLite BLOB 存储", zorder=3)

    for bi, v in zip(b1, sep_a):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, color=C_BLUE_EDGE, fontweight="bold")
    for bi, v in zip(b2, blob_a):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, color=C_ORANGE_EDGE, fontweight="bold")

    # Annotate WAL advantage ratios
    ax1.annotate("快 4.2×", xy=(1.0, blob_a[1] + 0.55), xytext=(1.0, 6.25), ha="center",
                 fontsize=8.6, fontweight="bold", color=C_RED_EDGE)
    ax1.annotate("持锁短 7.3×", xy=(3.0, blob_a[3] + 0.55), xytext=(3.0, 6.25), ha="center",
                 fontsize=8.6, fontweight="bold", color=C_RED_EDGE)
    ax1.axvline(1.5, color="#9AA3AE", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.4)
    ax1.set_ylabel("耗时 / 持锁时长（ms）", fontsize=9.5)
    ax1.set_ylim(0, 7.0)
    ax1.set_title("(a) 1 写 2 读并发单条写入与写锁持有时长（10 轮均值）", fontsize=9.7, pad=8, fontweight="bold")

    # (b) 4-PNG reader end-to-end latency (log scale): delete vs WAL
    style_ax(ax2, "y")
    labels_b = ["4 图读均值\n(delete)", "4 图读 P95\n(delete)", "4 图读均值\n(WAL)", "4 图读 P95\n(WAL)"]
    sep_b = [
        cmp_def["A_separate"]["delete_reader_total_all_mean_ms"],
        cmp_def["A_separate"]["delete_reader_total_all_p95_ms"],
        cmp_def["A_separate"]["wal_reader_total_all_mean_ms"],
        cmp_def["A_separate"]["wal_reader_total_all_p95_ms"],
    ]
    blob_b = [
        cmp_def["B_blob"]["delete_reader_total_all_mean_ms"],
        cmp_def["B_blob"]["delete_reader_total_all_p95_ms"],
        cmp_def["B_blob"]["wal_reader_total_all_mean_ms"],
        cmp_def["B_blob"]["wal_reader_total_all_p95_ms"],
    ]
    b3 = ax2.bar(x - w / 2, sep_b, width=w, color=C_BLUE, edgecolor=C_BLUE_EDGE, linewidth=0.9, zorder=3)
    b4 = ax2.bar(x + w / 2, blob_b, width=w, color=C_ORANGE, edgecolor=C_ORANGE_EDGE, linewidth=0.9, zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(0.08, 2200)
    for bi, v in zip(b3, sep_b):
        fmt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        ax2.text(bi.get_x() + bi.get_width() / 2, v * 1.18, fmt, ha="center", va="bottom", fontsize=8.0, color=C_BLUE_EDGE, fontweight="bold")
    for bi, v in zip(b4, blob_b):
        fmt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        ax2.text(bi.get_x() + bi.get_width() / 2, v * 1.18, fmt, ha="center", va="bottom", fontsize=8.0, color=C_ORANGE_EDGE, fontweight="bold")

    ax2.axvline(1.5, color="#9AA3AE", linestyle="--", linewidth=0.9)
    ax2.text(2.5, 45.0, "开启 WAL 后\n读延迟降幅 > 99.6%\n（细粒度锁冲突归零）", ha="center", va="center",
             fontsize=8.5, fontweight="bold", color=C_GREEN_EDGE,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#EDF7F0", edgecolor=C_GREEN, linewidth=0.9))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=8.4)
    ax2.set_ylabel("4 图读端到端延迟（ms，对数刻度）", fontsize=9.5)
    ax2.set_title("(b) 1 写 2 读（默认 5 s 退避）读端到端延迟对照", fontsize=9.7, pad=8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.6, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_8_wal_vs_delete_storage.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 6. NEW Fig 5.9: Rotation & brightness robustness boundary (2-panel line chart)
# ---------------------------------------------------------------------------
def draw_fig5_9_robustness():
    d = json.loads((DATA_1204 / "exp3_robustness_angle_light.json").read_text(encoding="utf-8"))
    by_cat = {cat: {r["condition_id"]: r for r in rows} for cat, rows in d["categories"].items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.25), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    rot_ids = ["rot_m15", "rot_m5", "baseline", "rot_p5", "rot_p15"]
    rot_x = np.array([-15, -5, 0, 5, 15], dtype=float)

    bri_ids = ["bright_m20", "baseline", "bright_p20"]
    bri_x = np.array([-20, 0, 20], dtype=float)

    series = [
        ("metal_nut", "image_auroc", "metal_nut · Image AUROC", C_BLUE, "-o", 6.0),
        ("metal_nut", "aupro_030", "metal_nut · AU-PRO@0.30", C_BLUE, "--^", 5.8),
        ("metal_nut", "pixel_ap", "metal_nut · Pixel AP", C_GREEN, "-s", 5.6),
        ("cable", "image_auroc", "cable · Image AUROC", C_ORANGE, "-o", 6.0),
        ("cable", "aupro_030", "cable · AU-PRO@0.30", C_ORANGE, "--^", 5.8),
        ("cable", "pixel_ap", "cable · Pixel AP", C_RED, "-s", 5.6),
    ]

    # (a) Rotation panel
    style_ax(ax1, "y")
    ax1.axvspan(-5, 5, color="#EEF4FC", alpha=0.85, zorder=0)
    ax1.axvline(-5, color=C_BLUE, linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.axvline(5, color=C_BLUE, linestyle=":", linewidth=0.9, alpha=0.7)

    for cat, mk, lbl, col, fmt, ms in series:
        ys = [by_cat[cat][cid][mk] for cid in rot_ids]
        ax1.plot(rot_x, ys, fmt, color=col, markersize=ms, linewidth=1.8, label=lbl, zorder=4)

    # Key annotations on rotation panel
    cable_ap_0 = by_cat["cable"]["baseline"]["pixel_ap"]
    cable_ap_m15 = by_cat["cable"]["rot_m15"]["pixel_ap"]
    cable_ap_p15 = by_cat["cable"]["rot_p15"]["pixel_ap"]
    ax1.annotate(f"{cable_ap_m15:.4f}\n(−0.0292)", xy=(-15, cable_ap_m15), xytext=(-14.5, 0.618),
                 fontsize=7.8, fontweight="bold", color=C_RED_EDGE,
                 arrowprops=dict(arrowstyle="->", color=C_RED_EDGE, lw=0.8))
    ax1.annotate(f"{cable_ap_p15:.4f}\n(−0.0275)", xy=(15, cable_ap_p15), xytext=(7.2, 0.618),
                 fontsize=7.8, fontweight="bold", color=C_RED_EDGE,
                 arrowprops=dict(arrowstyle="->", color=C_RED_EDGE, lw=0.8))
    ax1.text(0, 0.625, "推荐工装偏角\n±5° 稳健区", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold", color=C_BLUE_EDGE,
             bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_BLUE, linewidth=0.8))

    ax1.set_xticks(rot_x)
    ax1.set_xticklabels(["−15°", "−5°", "0°", "+5°", "+15°"], fontsize=9.2)
    ax1.set_xlim(-17.5, 17.5)
    ax1.set_ylim(0.60, 1.04)
    ax1.set_xlabel("工装旋转偏角", fontsize=9.5)
    ax1.set_ylabel("检测与定位指标得分", fontsize=9.5)
    ax1.set_title("(a) 工装旋转偏角扰动（±5° / ±15°）", fontsize=10.0, pad=8, fontweight="bold")

    # (b) Brightness panel
    style_ax(ax2, "y")
    ax2.axvspan(-20, 20, color="#EDF7F0", alpha=0.45, zorder=0)
    for cat, mk, lbl, col, fmt, ms in series:
        ys = [by_cat[cat][cid][mk] for cid in bri_ids]
        ax2.plot(bri_x, ys, fmt, color=col, markersize=ms, linewidth=1.8, zorder=4)

    # Annotate cable Pixel AP stability at ±20%
    cb_m20 = by_cat["cable"]["bright_m20"]["pixel_ap"]
    cb_p20 = by_cat["cable"]["bright_p20"]["pixel_ap"]
    ax2.text(-20, cb_m20 - 0.018, f"{cb_m20:.4f}", ha="center", va="top", fontsize=7.8, color=C_RED_EDGE, fontweight="bold")
    ax2.text(20, cb_p20 - 0.018, f"{cb_p20:.4f}", ha="center", va="top", fontsize=7.8, color=C_RED_EDGE, fontweight="bold")
    ax2.text(0, 0.625, "±20% 亮度波动内\nAUROC 降幅 ≤ 0.0021\nPixel AP 降幅 ≤ 0.0060", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold", color=C_GREEN_EDGE,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_GREEN, linewidth=0.8))

    ax2.set_xticks(bri_x)
    ax2.set_xticklabels(["−20% (0.8×)", "基准 (1.0×)", "+20% (1.2×)"], fontsize=9.0)
    ax2.set_xlim(-25, 25)
    ax2.set_ylim(0.60, 1.04)
    ax2.set_xlabel("图像亮度变化", fontsize=9.5)
    ax2.set_title("(b) 光照亮度波动扰动（±20%）", fontsize=10.0, pad=8, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.6, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = OUT_DIR / "fig5_9_robustness_angle_light.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 7. Composite UI Screenshots for Ch 4 (Fig 4.3 & Fig 4.4)
# ---------------------------------------------------------------------------
def trim_bottom_bg(im: Image.Image, pad_bottom: int = 36) -> Image.Image:
    """Trim uniform #F5F6F8 empty footer from full-viewport screenshots so composite stays compact."""
    arr = np.asarray(im)
    bg = arr[-2, 10].astype(int)
    diff = np.abs(arr.astype(int) - bg).max(axis=2)
    non_bg_rows = np.where((diff > 6).any(axis=1))[0]
    if len(non_bg_rows) == 0:
        return im
    bottom = min(im.height, int(non_bg_rows[-1]) + pad_bottom)
    return im.crop((0, 0, im.width, bottom))


def compose_vertical_pair(img_a_path: Path, label_a: str, img_b_path: Path, label_b: str, out_path: Path, target_w: int = 1800):
    im_a = trim_bottom_bg(Image.open(img_a_path).convert("RGB"))
    im_b = trim_bottom_bg(Image.open(img_b_path).convert("RGB"))

    def resize_w(im: Image.Image, w: int) -> Image.Image:
        h = int(round(im.height * w / im.width))
        return im.resize((w, h), Image.Resampling.LANCZOS)

    a = resize_w(im_a, target_w)
    b = resize_w(im_b, target_w)

    font_path = "/usr/share/fonts/windows-fonts/msyhbd.ttc"
    if not Path(font_path).exists():
        font_path = "/usr/share/fonts/windows-fonts/simhei.ttf"
    font = ImageFont.truetype(font_path, 28)

    pad = 24
    bar_h = 46
    gap = 26
    total_w = target_w + 2 * pad
    total_h = pad + bar_h + a.height + gap + bar_h + b.height + pad

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Panel A
    y = pad
    draw.rectangle([pad, y, pad + target_w, y + bar_h], fill=(242, 245, 250), outline=(198, 206, 218), width=2)
    draw.text((pad + 16, y + 8), label_a, fill=(30, 58, 95), font=font)
    y += bar_h
    canvas.paste(a, (pad, y))
    draw.rectangle([pad, y, pad + target_w, y + a.height], outline=(198, 206, 218), width=2)

    # Panel B
    y += a.height + gap
    draw.rectangle([pad, y, pad + target_w, y + bar_h], fill=(242, 245, 250), outline=(198, 206, 218), width=2)
    draw.text((pad + 16, y + 8), label_b, fill=(30, 58, 95), font=font)
    y += bar_h
    canvas.paste(b, (pad, y))
    draw.rectangle([pad, y, pad + target_w, y + b.height], outline=(198, 206, 218), width=2)

    canvas.save(out_path, format="PNG", optimize=True)
    print("Saved", out_path, canvas.size)


def main():
    draw_fig5_1()
    draw_fig5_2()
    draw_fig5_4_coreset()
    draw_fig5_6_onnx_speedup()
    draw_fig5_8_wal_storage()
    draw_fig5_9_robustness()

    # Fig 4.3: Standard mode (missed edge glue) vs Edge review mode (detected + threshold review alert)
    compose_vertical_pair(
        SHOTS_1204 / "01_detect_grid_glue008_standard_mode.png",
        "(a) 标准中心裁剪模式（224×224）：grid/test/glue/008.png 得分 1.33092 < T_p95 1.8578，边缘胶痕被裁切漏检",
        SHOTS_1204 / "02_detect_grid_glue008_edge_review_threshold.png",
        "(b) 边缘复核模式（重叠四窗口 + Agg-2）：得分 1.42031 ≥ T_p95 1.3855，左上边缘胶痕精准标红并提示“疑似异常（建议复核）”",
        OUT_DIR / "fig4_3_dual_mode_comparison.png",
        target_w=1800,
    )

    # Fig 4.4: Batch descending queue + Model Info inventory
    compose_vertical_pair(
        SHOTS_1204 / "03_batch_queue_descending.png",
        "(a) 批量队列检测工作台：按异常分数降序置顶可疑样本，点击条目联动切换下方 2×2 四视图检视",
        SHOTS_1204 / "04_model_info_inventory.png",
        "(b) 模型信息与只读特征库资产页：展示五类特征向量数、载荷大小、SHA-256 摘要、推荐模式与开发集参考阈值 T_p95",
        OUT_DIR / "fig4_4_batch_and_model_info.png",
        target_w=1800,
    )


if __name__ == "__main__":
    main()
