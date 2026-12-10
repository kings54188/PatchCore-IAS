#!/usr/bin/env python3
"""Generate publication-grade monochrome academic engineering vector diagrams
(Fig 4.1 & Fig 4.2) strictly matching Ch 3 (Fig 3.1-3.3) visual language:
pure white background, crisp 0.9 pt black/dark-gray rectangular boxes,
ultra-light #F6F7F9 tier shading, strictly orthogonal arrows, zero colored
headers/badges/pills, dashed gray failure branches with hollow dots.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle

OUT_DIR = Path("/home/k/projects/exeriment/论文正式版初稿/build/assets/v82")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Strict Ch 3 monochrome academic palette
INK_BLACK = "#1A1A1A"
INK_DARK = "#2B2B2B"
INK_SUB = "#4A4A4A"
INK_MUTE = "#6B6B6B"
LINE_MAIN = "#222222"
LINE_SOFT = "#555555"
LINE_DASH = "#707070"
FILL_TIER = "#F6F7F9"
FILL_LABEL = "#ECEFF2"
FILL_WHITE = "#FFFFFF"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def rect(ax, x, y, w, h, fc=FILL_WHITE, ec=LINE_MAIN, lw=0.95, ls="-", zorder=2):
    r = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder)
    ax.add_patch(r)
    return r


def ortho_arrow(ax, pts, color=LINE_MAIN, lw=1.0, ls="-", head="end", zorder=5, ms=10):
    """Draw strictly orthogonal polyline with crisp arrowhead(s)."""
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="butt")
        p_a, p_b = pts[-2], pts[-1]
    else:
        p_a, p_b = pts[0], pts[1]
    style = "-|>" if head == "end" else ("<|-|>" if head == "both" else "-")
    arr = FancyArrowPatch(
        p_a, p_b, arrowstyle=style, mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(arr)
    if head == "both" and len(pts) > 2:
        # Add arrowhead at start segment as well
        arr0 = FancyArrowPatch(
            pts[1], pts[0], arrowstyle="-|>", mutation_scale=ms,
            color=color, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(arr0)


def build_fig4_1():
    fig, ax = plt.subplots(figsize=(11.4, 6.2), dpi=300)
    ax.set_xlim(0, 11.45)
    ax.set_ylim(0, 6.25)
    ax.axis("off")
    fig.patch.set_facecolor(FILL_WHITE)

    def draw_tier(y, h, title, subtitle):
        # Outer tier frame: crisp 0.9 pt rectangle, ultra-light gray fill
        rect(ax, 0.22, y, 10.42, h, fc=FILL_TIER, ec=LINE_SOFT, lw=0.9, ls="-", zorder=1)
        # Left tier label cell separated by crisp vertical rule
        rect(ax, 0.22, y, 1.50, h, fc=FILL_LABEL, ec=LINE_SOFT, lw=0.9, zorder=2)
        ax.text(0.97, y + h * 0.62, title, ha="center", va="center",
                fontsize=9.3, fontweight="bold", color=INK_BLACK, zorder=3)
        ax.text(0.97, y + h * 0.31, subtitle, ha="center", va="center",
                fontsize=7.3, color=INK_SUB, linespacing=1.28, zorder=3)

    def draw_card(x, y, w, h, title, body, title_sep=True):
        rect(ax, x, y, w, h, fc=FILL_WHITE, ec=LINE_MAIN, lw=0.9, zorder=3)
        if title_sep:
            sep_y = y + h - 0.33
            ax.plot([x + 0.10, x + w - 0.10], [sep_y, sep_y], color="#D4D8DD", lw=0.7, zorder=4)
            ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=INK_BLACK, zorder=4)
            ax.text(x + w / 2, y + (h - 0.33) / 2, body, ha="center", va="center",
                    fontsize=7.15, color=INK_SUB, linespacing=1.34, zorder=4)
        else:
            ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                    fontsize=8.5, fontweight="bold", color=INK_BLACK, zorder=4)
            ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center",
                    fontsize=7.15, color=INK_SUB, linespacing=1.34, zorder=4)

    # ---- Tier 1: Presentation Layer (y = 4.88 .. 6.08, h = 1.20) ----
    draw_tier(4.88, 1.20, "展示交互层", "本地 Web 工作台")
    draw_card(1.88, 4.99, 3.60, 0.98, "表面检测工作台",
              "单图 / 批量队列排检 · 双模式切换\n可选参考阈值开关（Tp95 / 自定义）\n2×2 大图联动检视与热图叠加")
    draw_card(5.64, 4.99, 2.40, 0.98, "历史记录管理",
              "类别 / 状态 / 协议三维筛选\n详情回查与 CSV 批量导出\n单条记录与四图连带删除")
    draw_card(8.20, 4.99, 2.28, 0.98, "模型信息页",
              "五类正常特征库清点\n条数 / 体积 / SHA-256 展示\n推荐模式与参考阈值")

    # ---- Tier 2: FastAPI Service Layer (y = 3.40 .. 4.48, h = 1.08) ----
    draw_tier(3.40, 1.08, "接口服务层", "FastAPI REST")
    draw_card(1.88, 3.51, 3.60, 0.86, "在线检测接口",
              "POST /api/detect · /api/detect/batch\n输入安全校验与 mode / backend / threshold 检查")
    draw_card(5.64, 3.51, 2.40, 0.86, "历史与导出接口",
              "GET /api/history · /{id} · /export\nDELETE /api/history/{id}（连带清理）")
    draw_card(8.20, 3.51, 2.28, 0.86, "资产与健康接口",
              "GET /api/models（特征库盘点）\nGET /api/health（后端状态检查）")

    # ---- Tier 3: Core Detection Engine (y = 1.74 .. 2.98, h = 1.24) ----
    draw_tier(1.74, 1.24, "核心检测引擎", "无 GPU 推理适配")
    draw_card(1.88, 1.85, 1.84, 1.02, "串行队列调度",
              "单工作线程串行执行\n请求互斥与排队保护")
    draw_card(3.90, 1.85, 2.08, 1.02, "双后端特征提取",
              "ONNX Runtime（默认）\nPyTorch（低内存回退）\n共享探测态 BN 骨干")
    draw_card(6.16, 1.85, 2.34, 1.02, "双模式预处理与融合",
              "标准中心裁剪 center224\n重叠四窗口 four_window_agg2\n256² 画布 + Agg-2 (K=256)")
    draw_card(8.68, 1.85, 1.80, 1.02, "检索判定与渲染",
              "FAISS 局部近邻检索\n可选阈值复核判定\n生成四类 PNG 视图")

    # Strictly horizontal arrows inside Tier 3
    for x1, x2 in [(3.72, 3.90), (5.98, 6.16), (8.50, 8.68)]:
        ortho_arrow(ax, [(x1, 2.36), (x2, 2.36)], color=LINE_MAIN, lw=0.95, ms=8)

    # ---- Tier 4: Assets & Persistence Layer (y = 0.16 .. 1.38, h = 1.22) ----
    draw_tier(0.16, 1.22, "资产与持久层", "只读库与分离存储")
    draw_card(1.88, 0.26, 4.18, 1.02, "只读冻结模型与五类正常特征库",
              "WideResNet50-2 骨干权重（PyTorch / ONNX）\n"
              "五类解耦 bank.npy（10% 核心集）与 SHA-256 校验\n"
              "开发集参考阈值配置（reference_thresholds.json）")
    draw_card(6.24, 0.26, 4.24, 1.02, "检测结果分离式持久化存储",
              "SQLite（WAL 模式 · 复合索引 idx_detections_cat_time）\n"
              "物理存储 protocol / backend / threshold / result\n"
              "本地四类 PNG（original / crop / heatmap / overlay）")

    # ---- Strictly orthogonal inter-tier arrows ----
    # Tier 1 <-> Tier 2
    ortho_arrow(ax, [(3.68, 4.88), (3.68, 4.48)], head="both", lw=1.0, ms=9)
    ax.text(3.78, 4.68, "HTTP / JSON（检测请求与结果）", ha="left", va="center", fontsize=7.2, color=INK_DARK)
    ortho_arrow(ax, [(6.84, 4.88), (6.84, 4.48)], head="both", lw=1.0, ms=9)
    ax.text(6.94, 4.68, "筛选 / CSV / 删除", ha="left", va="center", fontsize=7.2, color=INK_DARK)
    ortho_arrow(ax, [(9.34, 4.88), (9.34, 4.48)], head="both", lw=1.0, ms=9)
    ax.text(9.44, 4.68, "资产查询", ha="left", va="center", fontsize=7.2, color=INK_DARK)

    # Tier 2 <-> Tier 3
    ortho_arrow(ax, [(3.68, 3.40), (3.68, 2.98)], head="both", lw=1.0, ms=9)
    ax.text(3.78, 3.19, "调度单图 / 批量检测任务并回传评分与四图", ha="left", va="center", fontsize=7.2, color=INK_DARK)

    # Tier 3 <-> Tier 4
    ortho_arrow(ax, [(3.97, 1.38), (3.97, 1.74)], head="end", lw=1.0, ms=9)
    ax.text(4.08, 1.56, "按类只读加载骨干与特征库", ha="left", va="center", fontsize=7.2, color=INK_DARK)

    ortho_arrow(ax, [(8.36, 1.74), (8.36, 1.38)], head="end", lw=1.0, ms=9)
    ax.text(8.47, 1.56, "事务协同写入记录与四类 PNG", ha="left", va="center", fontsize=7.2, color=INK_DARK)

    # Right-side orthogonal bypass: Tier 2 <-> Tier 4 Persistence (History / Export / Delete)
    cx = 11.02
    ax.plot([10.64, cx, cx, 10.64], [3.94, 3.94, 0.77, 0.77], color=LINE_SOFT, lw=0.95, ls="--", zorder=4)
    ortho_arrow(ax, [(10.84, 3.94), (10.64, 3.94)], color=LINE_SOFT, lw=0.95, head="end", ms=8)
    ortho_arrow(ax, [(10.84, 0.77), (10.64, 0.77)], color=LINE_SOFT, lw=0.95, head="end", ms=8)
    ax.text(cx, 2.36, "历史查询\nCSV 导出\n连带删除", ha="center", va="center", fontsize=6.9, color=INK_DARK,
            linespacing=1.28, zorder=6,
            bbox=dict(boxstyle="square,pad=0.22", fc=FILL_WHITE, ec=LINE_SOFT, lw=0.7))

    out = OUT_DIR / "fig4_1_system_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor=FILL_WHITE)
    plt.close(fig)
    print(f"Saved {out}")


def build_fig4_2():
    fig, ax = plt.subplots(figsize=(11.4, 5.55), dpi=300)
    ax.set_xlim(0, 11.45)
    ax.set_ylim(0, 5.55)
    ax.axis("off")
    fig.patch.set_facecolor(FILL_WHITE)

    def draw_node(x, y, w, h, title, body, bg=FILL_WHITE):
        rect(ax, x, y, w, h, fc=bg, ec=LINE_MAIN, lw=0.95, zorder=2)
        # Subtle header band in light neutral gray (strictly monochrome)
        hh = 0.34
        rect(ax, x, y + h - hh, w, hh, fc=FILL_LABEL, ec=LINE_MAIN, lw=0.9, zorder=3)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=INK_BLACK, zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                fontsize=7.1, color=INK_SUB, linespacing=1.35, zorder=4)

    def draw_fail(cx, y_top, y_bot, label):
        ax.plot([cx, cx], [y_top, y_bot + 0.24], color=LINE_DASH, lw=0.95, ls=(0, (3.5, 2.5)), zorder=3)
        ax.add_patch(Circle((cx, y_bot + 0.24), radius=0.048, facecolor=FILL_WHITE, edgecolor=LINE_DASH, lw=1.0, zorder=4))
        ax.text(cx, y_bot - 0.04, label, ha="center", va="top", fontsize=7.0, color=INK_SUB, linespacing=1.26, zorder=4)

    # ---- Top Row: 5 sequential steps (y = 3.82 .. 5.34, h = 1.52) ----
    top_y, top_h = 3.82, 1.52
    nodes = [
        (0.20, 1.84, "1. 用户提交", "选择类别、检测模式\n推理后端与可选阈值\n上传单图 / 批量图像"),
        (2.34, 1.92, "2. 输入校验与解码", "格式 / 体积 / 像素检查\n单帧多帧与 MIME 拦截\nEXIF 自动转正 · RGB"),
        (4.56, 1.90, "3. 调度与引擎就绪", "单工作线程串行排队\n按类复用只读特征库\n就绪 ONNX / PyTorch"),
        (6.76, 2.08, "4. 双模式预处理", "标准中心裁剪 224×224\n或重叠四窗口 256×256\n（共享冻结特征库）"),
        (9.14, 2.00, "5. 推理与阈值渲染", "ONNX / PyTorch 推理\nFAISS 检索 / Agg-2 融合\n可选参考阈值判定与四图"),
    ]
    for nx, nw, ntitle, nbody in nodes:
        draw_node(nx, top_y, nw, top_h, ntitle, nbody)

    # Horizontal arrows between top nodes
    mid_top = top_y + (top_h - 0.34) / 2
    for i in range(len(nodes) - 1):
        x1 = nodes[i][0] + nodes[i][1]
        x2 = nodes[i + 1][0]
        ortho_arrow(ax, [(x1, mid_top), (x2, mid_top)], color=LINE_MAIN, lw=1.0, ms=9)

    # Dashed gray failure branches from steps 2, 3, 5
    draw_fail(2.34 + 1.92 / 2, top_y, 3.16, "输入无效或越界\n（HTTP 400 / 422）")
    draw_fail(4.56 + 1.90 / 2, top_y, 3.16, "资产缺失或加载失败\n（HTTP 500 / 503）")
    draw_fail(9.14 + 2.00 / 2, top_y, 3.16, "推理或数值异常\n（HTTP 500）")

    # Strictly orthogonal right-side turn-around from Step 5 -> Step 6
    bot_y, bot_h = 1.00, 1.50
    mid_bot = bot_y + (bot_h - 0.34) / 2
    ortho_arrow(ax, [(11.14, mid_top), (11.34, mid_top), (11.34, mid_bot), (10.86, mid_bot)],
                color=LINE_MAIN, lw=1.0, ms=9)

    # ---- Bottom Right: Step 6 Persistence (x = 5.84 .. 10.86, w = 5.02) ----
    rect(ax, 5.84, bot_y, 5.02, bot_h, fc=FILL_TIER, ec=LINE_MAIN, lw=0.95, zorder=2)
    rect(ax, 5.84, bot_y + bot_h - 0.34, 5.02, 0.34, fc=FILL_LABEL, ec=LINE_MAIN, lw=0.9, zorder=3)
    ax.text(5.84 + 5.02 / 2, bot_y + bot_h - 0.17, "6. 保存检测结果（SQLite WAL 与四类 PNG 事务协同写入）",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=INK_BLACK, zorder=4)

    # Sub-box A: SQLite WAL
    rect(ax, 6.02, bot_y + 0.14, 2.30, 0.88, fc=FILL_WHITE, ec=LINE_SOFT, lw=0.85, zorder=3)
    ax.text(6.02 + 1.15, bot_y + 0.80, "SQLite（WAL + 复合索引）", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=INK_BLACK, zorder=4)
    ax.text(6.02 + 1.15, bot_y + 0.40, "写入 score / result / threshold\nprotocol · backend · bank_sha256",
            ha="center", va="center", fontsize=6.85, color=INK_SUB, linespacing=1.32, zorder=4)

    # Sub-box B: 4 PNGs
    rect(ax, 8.48, bot_y + 0.14, 2.20, 0.88, fc=FILL_WHITE, ec=LINE_SOFT, lw=0.85, zorder=3)
    ax.text(8.48 + 1.10, bot_y + 0.80, "四类 PNG（同一记录 ID）", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=INK_BLACK, zorder=4)
    ax.text(8.48 + 1.10, bot_y + 0.40, "original · crop · heatmap · overlay\n独占写盘（xb）防覆盖",
            ha="center", va="center", fontsize=6.85, color=INK_SUB, linespacing=1.32, zorder=4)

    # Failure branch under Step 6
    draw_fail(5.84 + 5.02 / 2, bot_y, 0.42, "写盘或入库失败：事务自动回滚 + 补偿清理已写 PNG（零孤儿文件）")

    # Arrow Step 6 -> Step 7
    ortho_arrow(ax, [(5.84, mid_bot), (4.84, mid_bot)], color=LINE_MAIN, lw=1.0, ms=9)
    ax.text(5.34, mid_bot + 0.17, "事务提交后", ha="center", va="center", fontsize=7.3, color=INK_DARK)

    # ---- Bottom Left: Step 7 UI Render (x = 0.20 .. 4.84, w = 4.64) ----
    draw_node(
        0.20, bot_y, 4.64, bot_h,
        "7. 页面回显与工作台交互",
        "异常分数与可选参考阈值复核提示（normal / 建议复核 / uncalibrated）\n"
        "2×2 大图视图（原图 / 输入 / 热图 / 叠加）与不透明度滑块 / 灯箱放大\n"
        "批量队列按分数降序置顶；支持历史三维筛选、CSV 导出与连带删除",
        bg=FILL_WHITE,
    )

    # Bottom-left monochrome legend
    ortho_arrow(ax, [(0.24, 0.34), (0.80, 0.34)], color=LINE_MAIN, lw=1.0, ms=8)
    ax.text(0.88, 0.34, "正常执行路径", ha="left", va="center", fontsize=7.4, color=INK_DARK)

    ax.plot([2.25, 2.75], [0.34, 0.34], color=LINE_DASH, lw=0.95, ls=(0, (3.5, 2.5)))
    ax.add_patch(Circle((2.77, 0.34), radius=0.045, facecolor=FILL_WHITE, edgecolor=LINE_DASH, lw=1.0, zorder=4))
    ax.text(2.90, 0.34, "虚线为失败分支，返回明确错误状态且不遗留脏数据", ha="left", va="center", fontsize=7.4, color=INK_SUB)

    out = OUT_DIR / "fig4_2_detection_workflow.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor=FILL_WHITE)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_fig4_1()
    build_fig4_2()
