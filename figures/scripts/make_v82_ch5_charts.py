#!/usr/bin/env python3
"""Generate all 9 Chapter 5 statistical charts in strict IEEE / Chinese Journal
of Computers publication style (de-AI'd, zero badges/callouts/slogans/bar-interior text,
300 DPI, inward ticks, 0.8 pt axes, low-saturation B&W-print-friendly palette + hatching).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path("/home/k/projects/exeriment/论文正式版初稿/build/assets/v82")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_1204 = Path("/home/k/projects/exeriment/论文补强实验_20261204/data")
EXP1_CONC_JSON = Path("/home/k/projects/exeriment/论文补强实验_20261201/data/exp1_concurrency/exp1_report.json")
EXP3_CORESET_JSON = Path("/home/k/projects/exeriment/论文补强实验_20261201/data/gpu_3090/exp3_coreset_seeds/exp3_report.json")
FEWSHOT_CSV = Path("/home/k/projects/exeriment/exeriment2/author-review-support-20261126/data/formal/fewshot-comparison.csv")
FOV_SUMMARY = Path("/home/k/projects/exeriment/exeriment2/experiments-v1/E1_0_fov_analysis/summary.json")
EXP4_AGG_JSON = Path("/home/k/projects/exeriment/exeriment2/v2-3090-suite-20261128/results_v2_bundle/cloud_final/exp4_armc_agg_ablation.json")

# Classic low-saturation scientific palette (B&W print friendly with hatching)
C_NAVY = "#2C4D75"
C_TERRA = "#B85A40"
C_SAGE = "#4E7A5B"
C_GRAY = "#7A8288"
C_DARK = "#222222"
BAR_EDGE = "#333333"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": C_DARK,
    "axes.linewidth": 0.8,
    "hatch.linewidth": 0.45,
    "hatch.color": "#FFFFFF",
    "xtick.color": C_DARK,
    "ytick.color": C_DARK,
    "text.color": "#1A1A1A",
})


def ieee_ax(ax, grid_axis="y", right_spine=False):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(right_spine)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.8)
        ax.spines[sp].set_color(C_DARK)
    if right_spine:
        ax.spines["right"].set_linewidth(0.8)
        ax.spines["right"].set_color(C_DARK)
    ax.tick_params(axis="both", which="both", direction="in", length=3.5, width=0.7, colors=C_DARK)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, color="#888888", alpha=0.22, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# 1. Fig 5.1: Full-shot 3-model comparison
# ---------------------------------------------------------------------------
def draw_fig5_1():
    pc = [0.9799, 0.6289, 0.9425]
    ad = [0.9798, 0.5719, 0.9021]
    ef = [0.9577, 0.5797, 0.8120]

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.65), dpi=300)
    models = ["PatchCore", "AnomalyDINO", "EfficientAD-S"]
    colors = [C_NAVY, C_TERRA, C_SAGE]
    hatches = ["", "///", "\\\\\\"]
    panels = [
        ("(a) 图像 AUROC（五类宏平均）", [pc[0], ad[0], ef[0]], (0.90, 1.008)),
        ("(b) D1 汇总 Pixel AP（五类宏平均）", [pc[1], ad[1], ef[1]], (0.45, 0.685)),
        ("(c) D1 AU-PRO@0.30（五类宏平均）", [pc[2], ad[2], ef[2]], (0.72, 0.995)),
    ]

    x = np.arange(3)
    for ax, (title, vals, ylim) in zip(axes, panels):
        ieee_ax(ax, "y")
        bars = ax.bar(x, vals, width=0.52, color=colors, edgecolor=BAR_EDGE, linewidth=0.6, zorder=3)
        for b, h, v in zip(bars, hatches, vals):
            if h:
                b.set_hatch(h)
            ax.text(b.get_x() + b.get_width() / 2, v + (ylim[1] - ylim[0]) * 0.022,
                    f"{v:.4f}", ha="center", va="bottom", fontsize=8.6, color=C_DARK)
        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=8.5, rotation=6)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9.6, pad=7, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8.5)

    axes[0].set_ylabel("指标得分", fontsize=9.3)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=BAR_EDGE, linewidth=0.6, hatch=h, label=m)
        for c, h, m in zip(colors, hatches, models)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_1_fullshot_models.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 2. Fig 5.2: Few-shot (1-shot / 4-shot) comparison
# ---------------------------------------------------------------------------
def draw_fig5_2():
    rows = {}
    with FEWSHOT_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "macro_five":
                rows[(r["model"], int(r["shot"]))] = r

    shots = [1, 4]
    x = np.array([0.0, 1.0])
    specs = [
        ("(a) 图像 AUROC", "image_auroc_mean", "image_auroc_std", (0.60, 1.03)),
        ("(b) D1 汇总 Pixel AP", "pixel_ap_mean", "pixel_ap_std", (0.24, 0.61)),
        ("(c) D1 AU-PRO@0.30", "aupro_30_mean", "aupro_30_std", (0.48, 0.96)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.65), dpi=300)
    for ax, (title, mk, sk, ylim) in zip(axes, specs):
        ieee_ax(ax, "y")
        pc_m = [float(rows[("PatchCore", s)][mk]) for s in shots]
        pc_s = [float(rows[("PatchCore", s)][sk]) for s in shots]
        ad_m = [float(rows[("AnomalyDINO", s)][mk]) for s in shots]
        ad_s = [float(rows[("AnomalyDINO", s)][sk]) for s in shots]

        ax.errorbar(x - 0.04, pc_m, yerr=pc_s, fmt="-o", color=C_NAVY, markerfacecolor=C_NAVY,
                    markeredgecolor=C_NAVY, markersize=5.8, linewidth=1.6, capsize=3.5, capthick=0.9,
                    label="PatchCore", zorder=4)
        ax.errorbar(x + 0.04, ad_m, yerr=ad_s, fmt="--s", color=C_TERRA, markerfacecolor="white",
                    markeredgecolor=C_TERRA, markeredgewidth=1.4, markersize=5.8, linewidth=1.6,
                    capsize=3.5, capthick=0.9, label="AnomalyDINO", zorder=4)

        span = ylim[1] - ylim[0]
        for xi, vm, vs in zip(x - 0.04, pc_m, pc_s):
            ax.text(xi, vm - vs - span * 0.042, f"{vm:.4f}", ha="center", va="top", fontsize=8.3, color=C_NAVY)
        for xi, vm, vs in zip(x + 0.04, ad_m, ad_s):
            ax.text(xi, vm + vs + span * 0.030, f"{vm:.4f}", ha="center", va="bottom", fontsize=8.3, color=C_TERRA)

        ax.set_xticks(x)
        ax.set_xticklabels(["1-shot", "4-shot"], fontsize=9.0)
        ax.set_xlim(-0.42, 1.42)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=9.6, pad=7, fontweight="bold")
        ax.tick_params(axis="y", labelsize=8.5)

    axes[0].set_ylabel("五类宏平均得分（均值 ± 标准差）", fontsize=9.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_2_fewshot_models.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 3. Fig 5.4: Coreset ratio 5%/10%/20% dual-axis (NO shadow band, NO badge!)
# ---------------------------------------------------------------------------
def draw_fig5_4_coreset():
    raw = json.loads(EXP3_CORESET_JSON.read_text(encoding="utf-8"))
    by_cr = {(r["category"], r["ratio_label"]): r for r in raw["summary"]}
    ratios = ["5%", "10%", "20%"]
    x = np.arange(3)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.85), dpi=300)
    cat_specs = [
        ("grid", "(a) 网格类（grid，候选池 206,976 条）", (0.315, 0.376), (1.3, 6.8)),
        ("screw", "(b) 螺钉类（screw，候选池 250,880 条）", (0.450, 0.483), (1.3, 7.8)),
    ]

    for ax, (cat, title, ylim_l, ylim_r) in zip(axes, cat_specs):
        ieee_ax(ax, "y", right_spine=False)
        ap_m = [by_cr[(cat, rk)]["d1_pixel_ap_mean"] for rk in ratios]
        ap_s = [by_cr[(cat, rk)]["d1_pixel_ap_std"] for rk in ratios]
        ret_m = [by_cr[(cat, rk)]["retrieval_mean_ms_mean"] for rk in ratios]
        ret_s = [by_cr[(cat, rk)]["retrieval_mean_ms_std"] for rk in ratios]

        # Only a thin subtle gray vertical dashed line at x=1 (10%)
        ax.axvline(1.0, color=C_GRAY, linestyle="--", linewidth=0.8, alpha=0.5, zorder=1)

        l1 = ax.errorbar(x, ap_m, yerr=ap_s, fmt="-o", color=C_NAVY, markerfacecolor=C_NAVY,
                         markeredgecolor=C_NAVY, markersize=5.8, linewidth=1.7, capsize=3.5, capthick=0.9,
                         label="D1 汇总 Pixel AP（左轴，3 种子均值 ± 标准差）", zorder=4)
        ax.set_ylabel("D1 汇总 Pixel AP", color=C_NAVY, fontsize=9.2)
        ax.tick_params(axis="y", direction="in", length=3.5, width=0.7, colors=C_NAVY, labelsize=8.5)
        ax.spines["left"].set_color(C_NAVY)
        ax.set_ylim(*ylim_l)

        span_l = ylim_l[1] - ylim_l[0]
        for idx_x, (xi, vm, vs) in enumerate(zip(x, ap_m, ap_s)):
            if idx_x == 2:
                ax.text(xi, vm - vs - span_l * 0.045, f"{vm:.4f}", ha="center", va="top", fontsize=8.3, color=C_NAVY)
            else:
                ax.text(xi, vm + vs + span_l * 0.042, f"{vm:.4f}", ha="center", va="bottom", fontsize=8.3, color=C_NAVY)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["bottom"].set_visible(False)
        ax2.spines["right"].set_linewidth(0.8)
        ax2.spines["right"].set_color(C_TERRA)
        l2 = ax2.errorbar(x, ret_m, yerr=ret_s, fmt="--s", color=C_TERRA, markerfacecolor="white",
                          markeredgecolor=C_TERRA, markeredgewidth=1.4, markersize=5.6, linewidth=1.6,
                          capsize=3.2, capthick=0.9, label="FAISS 检索均值耗时（右轴，ms/图）", zorder=3)
        ax2.set_ylabel("FAISS 检索耗时（ms/图）", color=C_TERRA, fontsize=9.2)
        ax2.tick_params(axis="y", direction="in", length=3.5, width=0.7, colors=C_TERRA, labelsize=8.5)
        ax2.set_ylim(*ylim_r)

        span_r = ylim_r[1] - ylim_r[0]
        for idx_x, (xi, vm, vs) in enumerate(zip(x, ret_m, ret_s)):
            if idx_x == 2:
                ax2.text(xi, vm + vs + span_r * 0.045, f"{vm:.2f} ms", ha="center", va="bottom", fontsize=8.2, color=C_TERRA)
            else:
                ax2.text(xi + 0.05, vm - vs - span_r * 0.052, f"{vm:.2f} ms", ha="center", va="top", fontsize=8.2, color=C_TERRA)

        ax.set_xticks(x)
        ax.set_xticklabels(ratios, fontsize=9.0)
        ax.set_xlabel("核心集保留比例", fontsize=9.2)
        ax.set_xlim(-0.35, 2.35)
        ax.set_title(title, fontsize=9.6, pad=7, fontweight="bold")

    fig.legend([l1, l2], ["D1 汇总 Pixel AP（左轴，3 种子均值 ± 标准差）", "FAISS 检索均值耗时（右轴，ms/图）"],
               loc="upper center", ncol=2, frameon=False, fontsize=9.0, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_4_coreset_dual_axis.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 4. Fig 5.6: ONNX vs PyTorch CPU (ZERO white text inside bars!)
# ---------------------------------------------------------------------------
def draw_fig5_6_onnx():
    onnx_d = json.loads((DATA_1204 / "exp_a_onnx_parity.json").read_text(encoding="utf-8"))
    http_d = json.loads((DATA_1204 / "exp1_online_dual_mode_http.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # (a) Five-class single-window inference PyTorch vs ONNX
    ieee_ax(ax1, "y")
    res = onnx_d["results"]
    cats = [r["category"] for r in res]
    pt_ms = [r["pytorch_mean_ms"] for r in res]
    ort_ms = [r["onnx_mean_ms"] for r in res]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax1.bar(x - w / 2, pt_ms, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, label="PyTorch (CPU)", zorder=3)
    b2 = ax1.bar(x + w / 2, ort_ms, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///", label="ONNX Runtime (CPU)", zorder=3)

    for bi, v in zip(b1, pt_ms):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, color=C_DARK)
    for bi, v in zip(b2, ort_ms):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, color=C_DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.8, rotation=8)
    ax1.set_ylabel("单图推理均值耗时（ms）", fontsize=9.2)
    ax1.set_ylim(0, 675)
    ax1.set_title(r"(a) 五类代表样本推理均值耗时（误差 $\leq 7.63\times 10^{-6}$）", fontsize=9.4, pad=7, fontweight="bold")

    # (b) Online HTTP dual-mode latency
    ieee_ax(ax2, "y")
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
    b3 = ax2.bar(x2 - w / 2, pt_vals, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, zorder=3)
    b4 = ax2.bar(x2 + w / 2, ort_vals, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///", zorder=3)

    for bi, v in zip(b3, pt_vals):
        ax2.text(bi.get_x() + bi.get_width() / 2, v + 32, f"{v:.0f}", ha="center", va="bottom", fontsize=7.9, color=C_DARK)
    for bi, v in zip(b4, ort_vals):
        ax2.text(bi.get_x() + bi.get_width() / 2, v + 32, f"{v:.0f}", ha="center", va="bottom", fontsize=7.9, color=C_DARK)

    ax2.axvline(1.5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=8.3)
    ax2.set_ylabel("在线服务实测均值耗时（ms）", fontsize=9.2)
    ax2.set_ylim(0, 2720)
    ax2.set_title("(b) 在线 Web 服务双模式预测与 HTTP 端到端耗时", fontsize=9.4, pad=7, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_6_onnx_dual_mode.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 5. Fig 5.7: Concurrency schemes (NO orange badge, NO orange dashed box, ZERO overlap!)
# ---------------------------------------------------------------------------
def draw_fig5_7_concurrency():
    d = json.loads(EXP1_CONC_JSON.read_text(encoding="utf-8"))["summary"]
    keys = ["A_serial_1", "B_thread_2", "B_thread_4", "B_proc_2", "B_proc_4"]
    xlabels = ["单线程\n串行", "2 线程\n局部隔离", "4 线程\n局部隔离", "2 进程池", "4 进程池"]
    x = np.arange(len(keys))

    thr_m = [d[k]["throughput_req_per_s"]["mean"] for k in keys]
    thr_s = [d[k]["throughput_req_per_s"]["std"] for k in keys]
    e2e_m = [d[k]["e2e_mean_s"]["mean"] for k in keys]
    p99_m = [d[k]["e2e_p99_s"]["mean"] for k in keys]
    rss_m = [d[k]["peak_rss_mib"]["mean"] for k in keys]
    rss_s = [d[k]["peak_rss_mib"]["std"] for k in keys]
    cpu_m = [d[k]["mean_cpu_pct_of_machine"]["mean"] for k in keys]

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(10.4, 4.35), dpi=300)

    # --- Panel (a): Throughput (bars) + E2E Mean & P99 (lines) ---
    ieee_ax(ax1, "y", right_spine=False)
    b_thr = ax1.bar(x, thr_m, width=0.46, yerr=thr_s, capsize=3.0, error_kw={"elinewidth": 0.9, "ecolor": C_DARK},
                    color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, alpha=0.88, label="吞吐量 (req/s)", zorder=2)
    ax1.set_ylim(0, 3.80)
    ax1.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax1.set_ylabel("吞吐量（req/s）", fontsize=9.2, color=C_NAVY)
    ax1.tick_params(axis="y", direction="in", length=3.5, width=0.7, colors=C_NAVY, labelsize=8.4)
    ax1.spines["left"].set_color(C_NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.3)
    ax1.set_title("(a) 吞吐量与端到端延迟", fontsize=9.6, pad=28, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.8)
    ax2.spines["right"].set_color(C_DARK)
    ax2.set_ylim(0, 7.15)
    ax2.set_yticks([0, 1.5, 3.0, 4.5, 6.0])
    ax2.set_ylabel("端到端延迟（s）", fontsize=9.2, color=C_DARK)
    ax2.tick_params(axis="y", direction="in", length=3.5, width=0.7, colors=C_DARK, labelsize=8.4)

    l_mean = ax2.plot(x, e2e_m, "-o", color=C_TERRA, markerfacecolor="white", markeredgecolor=C_TERRA,
                      markeredgewidth=1.4, markersize=5.6, linewidth=1.7, label="端到端均值 (s)", zorder=5)[0]
    l_p99 = ax2.plot(x, p99_m, "--s", color="#7A3333", markerfacecolor="#7A3333", markeredgecolor="#7A3333",
                     markersize=5.2, linewidth=1.6, label="端到端 P99 (s)", zorder=5)[0]

    for idx_i, (xi, tm, ts) in enumerate(zip(x, thr_m, thr_s)):
        y_off = 0.23 if idx_i == 0 else 0.08
        ax1.text(xi, tm + ts + y_off, f"{tm:.2f}", ha="center", va="bottom", fontsize=8.0, color=C_NAVY, fontweight="bold")
    for xi, vm in zip(x, e2e_m):
        ax2.text(xi, vm - 0.30, f"{vm:.3f}", ha="center", va="top", fontsize=7.6, color=C_TERRA,
                 bbox=dict(boxstyle="square,pad=0.09", fc="white", ec="none", alpha=0.88), zorder=6)
    for xi, vp in zip(x, p99_m):
        ax2.text(xi, vp + 0.22, f"{vp:.3f}", ha="center", va="bottom", fontsize=7.8, color="#7A3333", zorder=6)

    ax1.legend([b_thr, l_mean, l_p99], ["吞吐量 (req/s)", "端到端均值 (s)", "端到端 P99 (s)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False, fontsize=7.8, handlelength=1.5, columnspacing=0.85)

    # --- Panel (b): Peak RSS (bars) + Whole-machine CPU % (line) ---
    ieee_ax(ax3, "y", right_spine=False)
    b_rss = ax3.bar(x, rss_m, width=0.46, yerr=rss_s, capsize=3.0, error_kw={"elinewidth": 0.9, "ecolor": C_DARK},
                    color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, alpha=0.88, label="峰值 RSS (MiB)", zorder=2)
    ax3.set_ylim(0, 8400)
    ax3.set_yticks([0, 2000, 4000, 6000, 8000])
    ax3.set_ylabel("峰值常驻内存 RSS（MiB）", fontsize=9.2, color=C_NAVY)
    ax3.tick_params(axis="y", direction="in", length=3.5, width=0.7, colors=C_NAVY, labelsize=8.4)
    ax3.spines["left"].set_color(C_NAVY)
    ax3.set_xticks(x)
    ax3.set_xticklabels(xlabels, fontsize=8.3)
    ax3.set_title("(b) 峰值常驻内存与整机 CPU 占用", fontsize=9.6, pad=28, fontweight="bold")

    ax4 = ax3.twinx()
    ax4.spines["top"].set_visible(False)
    ax4.spines["left"].set_visible(False)
    ax4.spines["bottom"].set_visible(False)
    ax4.spines["right"].set_linewidth(0.8)
    ax4.spines["right"].set_color(C_SAGE)
    ax4.set_ylim(0, 104)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_ylabel("整机 CPU 占用率（%）", fontsize=9.2, color=C_SAGE)
    ax4.tick_params(axis="y", direction="in", length=3.5, width=0.7, colors=C_SAGE, labelsize=8.4)

    l_cpu = ax4.plot(x, cpu_m, "-^", color=C_SAGE, markerfacecolor="white", markeredgecolor=C_SAGE,
                     markeredgewidth=1.4, markersize=6.0, linewidth=1.7, label="整机 CPU (%)", zorder=5)[0]

    for idx_i, (xi, rm, rs) in enumerate(zip(x, rss_m, rss_s)):
        if idx_i == 4:
            ax3.text(xi + 0.16, rm + rs + 120, f"{rm:.1f}", ha="center", va="bottom", fontsize=7.9, color=C_NAVY, fontweight="bold")
        else:
            y_off = 220 if idx_i == 1 else 150
            ax3.text(xi, rm + rs + y_off, f"{rm:.1f}", ha="center", va="bottom", fontsize=7.9, color=C_NAVY, fontweight="bold")
    for idx_i, (xi, cm) in enumerate(zip(x, cpu_m)):
        if idx_i == 4:
            ax4.text(xi, cm + 3.6, f"{cm:.1f}%", ha="center", va="bottom", fontsize=8.0, color=C_SAGE, fontweight="bold", zorder=6)
        else:
            ax4.text(xi, cm - 4.2, f"{cm:.1f}%", ha="center", va="top", fontsize=7.9, color=C_SAGE, fontweight="bold",
                     bbox=dict(boxstyle="square,pad=0.10", fc="white", ec="none", alpha=0.88), zorder=6)

    ax3.legend([b_rss, l_cpu], ["峰值 RSS (MiB)", "整机 CPU (%)"],
               loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=False, fontsize=8.0)

    fig.tight_layout(w_pad=2.2)
    out = OUT_DIR / "fig5_7_concurrency_schemes.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 6. Fig 5.8: SQLite delete vs WAL (ZERO green popup, ZERO floating 4.2x/7.3x slogans!)
# ---------------------------------------------------------------------------
def draw_fig5_8_wal():
    d = json.loads((DATA_1204 / "exp2_sqlite_wal_vs_delete.json").read_text(encoding="utf-8"))
    cmp_def = d["comparison_vs_delete"]["default_busy5s_1W_2R"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.95), dpi=300)
    x = np.arange(4)
    w = 0.36

    # (a) Write total & write-lock hold
    ieee_ax(ax1, "y")
    labels_a = ["单条总写入\n(delete)", "单条总写入\n(WAL)", "写锁持有\n(delete)", "写锁持有\n(WAL)"]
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
    b1 = ax1.bar(x - w / 2, sep_a, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, label="分离存储 (SQLite+4PNG)", zorder=3)
    b2 = ax1.bar(x + w / 2, blob_a, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///", label="SQLite BLOB 存储", zorder=3)

    for bi, v in zip(b1, sep_a):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 0.11, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=C_DARK)
    for bi, v in zip(b2, blob_a):
        ax1.text(bi.get_x() + bi.get_width() / 2, v + 0.11, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color=C_DARK)

    ax1.axvline(1.5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.4)
    ax1.set_ylabel("耗时 / 持锁时长（ms）", fontsize=9.2)
    ax1.set_ylim(0, 6.4)
    ax1.set_title("(a) 1 写 2 读并发单条写入与写锁持有时长（均值）", fontsize=9.4, pad=7, fontweight="bold")

    # (b) 4-PNG reader latency (log scale)
    ieee_ax(ax2, "y")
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
    b3 = ax2.bar(x - w / 2, sep_b, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, zorder=3)
    b4 = ax2.bar(x + w / 2, blob_b, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///", zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(0.08, 1800)
    for bi, v in zip(b3, sep_b):
        fmt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        ax2.text(bi.get_x() + bi.get_width() / 2, v * 1.18, fmt, ha="center", va="bottom", fontsize=7.9, color=C_DARK)
    for bi, v in zip(b4, blob_b):
        fmt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        ax2.text(bi.get_x() + bi.get_width() / 2, v * 1.18, fmt, ha="center", va="bottom", fontsize=7.9, color=C_DARK)

    ax2.axvline(1.5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, fontsize=8.4)
    ax2.set_ylabel("4 图读端到端延迟（ms，对数刻度）", fontsize=9.2)
    ax2.set_title("(b) 1 写 2 读（默认 5 s 退避）读端到端延迟对照", fontsize=9.4, pad=7, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    out = OUT_DIR / "fig5_8_wal_vs_delete_storage.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 7. Fig 5.9: Rotation & brightness robustness (NO boxes, NO red arrows, NO colored bands!)
# ---------------------------------------------------------------------------
def draw_fig5_9_robustness():
    d = json.loads((DATA_1204 / "exp3_robustness_angle_light.json").read_text(encoding="utf-8"))
    by_cat = {cat: {r["condition_id"]: r for r in rows} for cat, rows in d["categories"].items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15), dpi=300, gridspec_kw={"width_ratios": [1.32, 1.0]})

    rot_ids = ["rot_m15", "rot_m5", "baseline", "rot_p5", "rot_p15"]
    rot_x = np.array([-15, -5, 0, 5, 15], dtype=float)
    bri_ids = ["bright_m20", "baseline", "bright_p20"]
    bri_x = np.array([-20, 0, 20], dtype=float)

    # Clear 6-curve encoding (B&W print friendly):
    # metal_nut = Navy + filled markers; cable = Terracotta + hollow white-filled markers
    # Image AUROC = solid + circle; AU-PRO@0.30 = dashed + triangle; Pixel AP = dash-dot + square
    series = [
        ("metal_nut", "image_auroc", "metal_nut · Image AUROC", C_NAVY, "-", "o", C_NAVY),
        ("metal_nut", "aupro_030",   "metal_nut · AU-PRO@0.30", C_NAVY, "--", "^", C_NAVY),
        ("metal_nut", "pixel_ap",    "metal_nut · Pixel AP",    C_NAVY, "-.", "s", C_NAVY),
        ("cable",     "image_auroc", "cable · Image AUROC",     C_TERRA, "-", "o", "white"),
        ("cable",     "aupro_030",   "cable · AU-PRO@0.30",     C_TERRA, "--", "^", "white"),
        ("cable",     "pixel_ap",    "cable · Pixel AP",        C_TERRA, "-.", "s", "white"),
    ]

    # (a) Rotation panel — ONLY subtle gray vertical dashed lines at ±5°
    ieee_ax(ax1, "y")
    ax1.axvline(-5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)
    ax1.axvline(5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)

    for cat, mk, lbl, col, ls, mk_s, mfc in series:
        ys = [by_cat[cat][cid][mk] for cid in rot_ids]
        ax1.plot(rot_x, ys, linestyle=ls, marker=mk_s, color=col, markerfacecolor=mfc,
                 markeredgecolor=col, markeredgewidth=1.3, markersize=5.6, linewidth=1.55, label=lbl, zorder=4)

    # Clean, non-intrusive endpoint values for cable Pixel AP at ±15° (no red arrows or boxes)
    c_m15 = by_cat["cable"]["rot_m15"]["pixel_ap"]
    c_0   = by_cat["cable"]["baseline"]["pixel_ap"]
    c_p15 = by_cat["cable"]["rot_p15"]["pixel_ap"]
    ax1.text(-15, c_m15 - 0.015, f"{c_m15:.4f}", ha="center", va="top", fontsize=7.8, color=C_TERRA)
    ax1.text(0,   c_0 - 0.015,   f"{c_0:.4f}",   ha="center", va="top", fontsize=7.8, color=C_TERRA)
    ax1.text(15,  c_p15 - 0.015, f"{c_p15:.4f}", ha="center", va="top", fontsize=7.8, color=C_TERRA)

    ax1.set_xticks(rot_x)
    ax1.set_xticklabels(["−15°", "−5°", "0°", "+5°", "+15°"], fontsize=8.8)
    ax1.set_xlim(-17.8, 17.8)
    ax1.set_ylim(0.62, 1.03)
    ax1.set_xlabel("工装旋转偏角", fontsize=9.2)
    ax1.set_ylabel("检测与定位指标得分", fontsize=9.2)
    ax1.set_title("(a) 工装旋转偏角扰动（±5° / ±15°）", fontsize=9.5, pad=7, fontweight="bold")

    # (b) Brightness panel — pure clean curves
    ieee_ax(ax2, "y")
    for cat, mk, lbl, col, ls, mk_s, mfc in series:
        ys = [by_cat[cat][cid][mk] for cid in bri_ids]
        ax2.plot(bri_x, ys, linestyle=ls, marker=mk_s, color=col, markerfacecolor=mfc,
                 markeredgecolor=col, markeredgewidth=1.3, markersize=5.6, linewidth=1.55, zorder=4)

    cb_m20 = by_cat["cable"]["bright_m20"]["pixel_ap"]
    cb_0   = by_cat["cable"]["baseline"]["pixel_ap"]
    cb_p20 = by_cat["cable"]["bright_p20"]["pixel_ap"]
    ax2.text(-20, cb_m20 - 0.015, f"{cb_m20:.4f}", ha="center", va="top", fontsize=7.8, color=C_TERRA)
    ax2.text(0,   cb_0 - 0.015,   f"{cb_0:.4f}",   ha="center", va="top", fontsize=7.8, color=C_TERRA)
    ax2.text(20,  cb_p20 - 0.015, f"{cb_p20:.4f}", ha="center", va="top", fontsize=7.8, color=C_TERRA)

    ax2.set_xticks(bri_x)
    ax2.set_xticklabels(["−20% (0.8×)", "基准 (1.0×)", "+20% (1.2×)"], fontsize=8.8)
    ax2.set_xlim(-26, 26)
    ax2.set_ylim(0.62, 1.03)
    ax2.set_xlabel("图像亮度变化", fontsize=9.2)
    ax2.set_title("(b) 光照亮度波动扰动（±20%）", fontsize=9.5, pad=7, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8.4,
               bbox_to_anchor=(0.5, 0.995), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    out = OUT_DIR / "fig5_9_robustness_angle_light.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 8. Fig 5.10: Five-class center-crop defect coverage (unified IEEE style)
# ---------------------------------------------------------------------------
def draw_fig5_10_fov_coverage():
    cats = ["metal_nut", "screw", "cable", "transistor", "grid"]
    summary = json.loads(FOV_SUMMARY.read_text(encoding="utf-8"))
    by_cat = {r["category"]: r for r in summary["by_category"]}
    mean = [by_cat[c]["per_image_mean_orig_coverage"] * 100.0 for c in cats]
    pooled = [by_cat[c]["pooled_orig_pixel_coverage"] * 100.0 for c in cats]

    fig, ax = plt.subplots(figsize=(8.6, 3.85), dpi=300)
    ieee_ax(ax, "y")
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w / 2, mean, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, label="单图均值覆盖率 (%)", zorder=3)
    b2 = ax.bar(x + w / 2, pooled, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///", label="汇总像素覆盖率 (%)", zorder=3)

    for bi, v in zip(b1, mean):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, color=C_DARK)
    for bi, v in zip(b2, pooled):
        ax.text(bi.get_x() + bi.get_width() / 2, v + 0.45, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2, color=C_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(70, 103.5)
    ax.set_yticks([70, 75, 80, 85, 90, 95, 100])
    ax.set_ylabel("中心裁剪缺陷覆盖率（%）", fontsize=9.5)
    ax.tick_params(axis="y", labelsize=8.8)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = OUT_DIR / "fig5_10_fov_coverage.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ---------------------------------------------------------------------------
# 9. Fig 5.15: Holdout Agg-0 vs Agg-2 (K=256) Margin & FPR@TPR=1.0
#    (ZERO green ↓ text, UNIFORM horizontal labels on BOTH panels!)
# ---------------------------------------------------------------------------
def draw_fig5_15_agg2():
    d = json.loads(EXP4_AGG_JSON.read_text(encoding="utf-8"))["stage2_holdout"]
    cats = ["metal_nut", "screw", "cable", "transistor", "grid"]
    xlabels = ["metal_nut", "screw", "cable", "transistor", "grid", "五类宏平均"]

    agg0_m = [d["per_category_agg0"][c]["margin"] for c in cats] + [d["macro_agg0"]["margin"]]
    agg2_m = [d["per_category_selected"][c]["margin"] for c in cats] + [d["macro_selected"]["margin"]]

    agg0_f = [d["per_category_agg0"][c]["fpr_at_tpr1_float"] for c in cats] + [d["macro_agg0"]["fpr_at_tpr1_float"]]
    agg2_f = [d["per_category_selected"][c]["fpr_at_tpr1_float"] for c in cats] + [d["macro_selected"]["fpr_at_tpr1_float"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.35), dpi=300)
    x = np.arange(len(xlabels))
    w = 0.37

    # --- Panel (a): Margin (uniform horizontal labels, zero bar touching) ---
    ieee_ax(ax1, "y")
    b1 = ax1.bar(x - w / 2, agg0_m, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6,
                 label="Agg-0（四窗口最大值）", zorder=3)
    b2 = ax1.bar(x + w / 2, agg2_m, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///",
                 label="Agg-2（融合画布 Top-256 平均）", zorder=3)
    ax1.axhline(0.0, color=C_DARK, linewidth=0.85, zorder=4)
    ax1.axvline(4.5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55)

    for idx_i, (bi, v) in enumerate(zip(b1, agg0_m)):
        cx = bi.get_x() + bi.get_width() / 2
        if idx_i == 0:
            # metal_nut +0.2778: right-align slightly left of orange bar border
            ax1.text(x[idx_i] - 0.03, v + 0.035, f"+{v:.4f}", ha="right", va="bottom", fontsize=6.9, color=C_NAVY)
        elif idx_i == 2:
            # cable -0.2014: right-align left of deeper orange bar
            ax1.text(x[idx_i] - 0.03, v - 0.04, f"{v:.4f}", ha="right", va="top", fontsize=6.9, color=C_NAVY)
        elif idx_i == 4:
            # grid -0.0065: right-align clearly below zero line
            ax1.text(x[idx_i] - 0.03, -0.055, f"{v:.4f}", ha="right", va="top", fontsize=6.9, color=C_NAVY)
        else:
            ax1.text(cx, v - 0.04, f"{v:.4f}", ha="center", va="top", fontsize=6.9, color=C_NAVY)

    for idx_i, (bi, v) in enumerate(zip(b2, agg2_m)):
        cx = bi.get_x() + bi.get_width() / 2
        if idx_i == 0:
            ax1.text(cx, v + 0.035, f"+{v:.4f}", ha="center", va="bottom", fontsize=6.9, color=C_TERRA)
        elif idx_i in (1, 3, 5):
            # Shorter negative right bars: left-align clearly right of deeper navy bar
            ax1.text(x[idx_i] + 0.04, v - 0.04, f"{v:.4f}", ha="left", va="top", fontsize=6.9, color=C_TERRA)
        elif idx_i == 4:
            # grid -0.0572: left-align slightly below its bar
            ax1.text(x[idx_i] + 0.04, v - 0.085, f"{v:.4f}", ha="left", va="top", fontsize=6.9, color=C_TERRA)
        else:
            ax1.text(cx + 0.03, v - 0.04, f"{v:.4f}", ha="center", va="top", fontsize=6.9, color=C_TERRA)

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8.3, rotation=14, ha="right")
    ax1.set_xlim(-0.62, 5.72)
    ax1.set_ylim(-1.10, 0.70)
    ax1.set_ylabel("正常–异常分数分离间隔 Margin", fontsize=9.2)
    ax1.set_title("(a) 正常–异常分数分离间隔（Margin）", fontsize=9.5, pad=7, fontweight="bold")

    # --- Panel (b): FPR@TPR=1.0 (uniform horizontal labels, zero bar touching) ---
    ieee_ax(ax2, "y")
    b3 = ax2.bar(x - w / 2, agg0_f, width=w, color=C_NAVY, edgecolor=BAR_EDGE, linewidth=0.6, zorder=3)
    b4 = ax2.bar(x + w / 2, agg2_f, width=w, color=C_TERRA, edgecolor=BAR_EDGE, linewidth=0.6, hatch="///", zorder=3)
    ax2.axvline(4.5, color=C_GRAY, linestyle="--", linewidth=0.75, alpha=0.55)

    for idx_i, (bi1, bi2, v1, v2) in enumerate(zip(b3, b4, agg0_f, agg2_f)):
        c1 = bi1.get_x() + bi1.get_width() / 2
        c2 = bi2.get_x() + bi2.get_width() / 2
        if abs(v1 - v2) < 1e-6:
            ax2.text((c1 + c2) / 2, max(v1, v2) + 0.009, f"{v1:.4f}", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
        else:
            ax2.text(c1, v1 + 0.009, f"{v1:.4f}", ha="center", va="bottom", fontsize=7.0, color=C_NAVY)
            # Shorter right bar: left-align clearly right of taller navy bar edge
            ax2.text(x[idx_i] + 0.04, v2 + 0.009, f"{v2:.4f}", ha="left", va="bottom", fontsize=7.0, color=C_TERRA)

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8.3, rotation=14, ha="right")
    ax2.set_xlim(-0.58, 5.75)
    ax2.set_ylim(0, 0.41)
    ax2.set_ylabel("越界误报比例 FPR@TPR=1.0", fontsize=9.2)
    ax2.set_title("(b) 零漏检门槛下误报比例（FPR@TPR=1.0）", fontsize=9.5, pad=7, fontweight="bold")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.91], w_pad=1.8)
    out = OUT_DIR / "fig5_15_holdout_agg2.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    draw_fig5_1()
    draw_fig5_2()
    draw_fig5_4_coreset()
    draw_fig5_6_onnx()
    draw_fig5_7_concurrency()
    draw_fig5_8_wal()
    draw_fig5_9_robustness()
    draw_fig5_10_fov_coverage()
    draw_fig5_15_agg2()
