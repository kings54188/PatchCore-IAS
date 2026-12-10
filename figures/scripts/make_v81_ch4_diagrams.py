#!/usr/bin/env python3
"""Generate publication-grade 300 DPI architecture & workflow diagrams (Fig 4.1 & Fig 4.2)
for PatchCore_V8.1_final.docx using the restrained industrial steel-blue palette."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle

OUT_DIR = Path("/home/k/projects/exeriment/论文正式版初稿/build/assets/v8")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Unified restrained industrial academic palette
STEEL_DARK = "#2B547E"
STEEL = "#3B6998"
STEEL_LIGHT = "#EBF2F7"
SLATE_BG = "#F5F7FA"
CARD_BG = "#FFFFFF"
BORDER = "#B6C6D6"
BORDER_DARK = "#5C7D9D"
TEXT_MAIN = "#1F2937"
TEXT_SUB = "#4B5563"
ARROW_COL = "#3B556E"
FAIL_COL = "#B04A4A"
FAIL_BG = "#FDF3F3"
ASSET_BG = "#F2F6FA"
DB_BG = "#F4F7F5"
DB_BORDER = "#6B9080"
DB_DARK = "#3D6B58"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def draw_rbox(ax, x, y, w, h, fc=CARD_BG, ec=BORDER, lw=1.2, r=0.12, zorder=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def draw_arrow(ax, p1, p2, color=ARROW_COL, lw=1.4, style="-|>", rad=0.0, ls="-", zorder=5, mutation=11):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style,
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def build_fig4_1():
    fig, ax = plt.subplots(figsize=(11.8, 6.6), dpi=300)
    ax.set_xlim(0, 11.85)
    ax.set_ylim(0, 6.65)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def draw_tier(y, h, num, title, subtitle, bg=SLATE_BG, ec=BORDER, badge_c=STEEL):
        draw_rbox(ax, 0.20, y, 10.85, h, fc=bg, ec=ec, lw=1.3, r=0.14, zorder=1)
        draw_rbox(ax, 0.20, y, 1.52, h, fc=badge_c, ec=badge_c, lw=1.0, r=0.12, zorder=2)
        ax.add_patch(FancyBboxPatch((1.54, y), 0.18, h, boxstyle="square,pad=0", fc=badge_c, ec="none", zorder=2))
        ax.text(0.96, y + h * 0.64, f"{num} {title}", ha="center", va="center",
                fontsize=9.4, fontweight="bold", color="#FFFFFF", zorder=3)
        ax.text(0.96, y + h * 0.34, subtitle, ha="center", va="center",
                fontsize=7.4, color="#DCE8F3", linespacing=1.28, zorder=3)

    # ---- Tier 1: Presentation / Workbench Layer (y=5.15 .. 6.45, h=1.30) ----
    draw_tier(5.15, 1.30, "①", "展示交互层", "工业检测工作台\n(HTML / JS / CSS)", bg=STEEL_LIGHT, ec=BORDER_DARK, badge_c=STEEL_DARK)
    t1_cards = [
        (1.90, 3.72, "表面检测工作台",
         "单图提交 · 批量队列排检（高分置顶）\n"
         "双模式切换 · 可选参考阈值开关（Tp95 / 自定义）\n"
         "2×2 大图联动检视 · 热图不透明度与灯箱放大"),
        (5.78, 2.52, "历史记录管理",
         "类别 / 判定状态 / 协议三维筛选\n"
         "详情回查 · CSV 汇总导出\n"
         "单条记录与四图连带删除"),
        (8.46, 2.42, "模型信息页",
         "五类正常特征库资产清单\n"
         "向量条数 · 载荷体积 · SHA-256\n"
         "推荐检测模式与参考阈值"),
    ]
    for cx, cw, title, body in t1_cards:
        draw_rbox(ax, cx, 5.27, cw, 1.06, fc=CARD_BG, ec=BORDER_DARK, lw=1.0, r=0.09, zorder=3)
        ax.text(cx + cw / 2, 6.13, title, ha="center", va="center", fontsize=8.7, fontweight="bold", color=STEEL_DARK, zorder=4)
        ax.text(cx + cw / 2, 5.65, body, ha="center", va="center", fontsize=7.05, color=TEXT_SUB, linespacing=1.35, zorder=4)

    # ---- Tier 2: FastAPI Service Layer (y=3.58 .. 4.78, h=1.20) ----
    draw_tier(3.58, 1.20, "②", "接口服务层", "FastAPI REST\n路由与前置校验", bg=SLATE_BG, ec=BORDER, badge_c=STEEL)
    t2_cards = [
        (1.90, 3.72, "在线检测接口",
         "POST /api/detect · POST /api/detect/batch\n"
         "输入安全与多帧拦截 · mode / backend / threshold 校验"),
        (5.78, 2.52, "历史与导出接口",
         "GET /api/history · /{id} · /export\n"
         "DELETE /api/history/{id}（连带清理）"),
        (8.46, 2.42, "资产与健康接口",
         "GET /api/models（特征库盘点）\n"
         "GET /api/health（引擎状态检查）"),
    ]
    for cx, cw, title, body in t2_cards:
        draw_rbox(ax, cx, 3.71, cw, 0.94, fc=CARD_BG, ec=BORDER, lw=1.0, r=0.09, zorder=3)
        ax.text(cx + cw / 2, 4.44, title, ha="center", va="center", fontsize=8.7, fontweight="bold", color=TEXT_MAIN, zorder=4)
        ax.text(cx + cw / 2, 4.02, body, ha="center", va="center", fontsize=6.95, color=TEXT_SUB, linespacing=1.38, zorder=4)

    # ---- Tier 3: Core Detection Engine (y=1.85 .. 3.20, h=1.35) ----
    draw_tier(1.85, 1.35, "③", "核心检测引擎", "本地无 GPU 推理\n与调度适配层", bg=STEEL_LIGHT, ec=BORDER_DARK, badge_c="#4A749C")
    t3_cards = [
        (1.90, 1.88, "串行队列调度",
         "单工作线程串行执行\n请求互斥与排队保护\n避免 CPU 过度争抢"),
        (3.96, 2.22, "双后端特征提取",
         "ONNX Runtime（默认加速）\nPyTorch（低内存回退）\n共享探测态 BN 冻结骨干"),
        (6.36, 2.48, "双模式预处理与融合",
         "标准中心裁剪 center224 (224²)\n重叠四窗口 four_window_agg2\n256² 画布融合 + Agg-2 (K=256)"),
        (9.02, 1.86, "检索判定与渲染",
         "FAISS 局部近邻检索\n可选阈值 normal / review\n生成四类 PNG 可视化"),
    ]
    for cx, cw, title, body in t3_cards:
        draw_rbox(ax, cx, 1.98, cw, 1.09, fc=CARD_BG, ec=BORDER_DARK, lw=1.0, r=0.09, zorder=3)
        ax.text(cx + cw / 2, 2.86, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color=STEEL_DARK, zorder=4)
        ax.text(cx + cw / 2, 2.38, body, ha="center", va="center", fontsize=7.0, color=TEXT_SUB, linespacing=1.36, zorder=4)

    for ax_x in [3.79, 6.19, 8.85]:
        draw_arrow(ax, (ax_x, 2.52), (ax_x + 0.16, 2.52), color=STEEL_DARK, lw=1.3, mutation=9)

    # ---- Tier 4: Assets & Persistence Layer (y=0.18 .. 1.48, h=1.30) ----
    draw_tier(0.18, 1.30, "④", "资产与持久层", "只读冻结模型资产\n与分离式落盘存储", bg="#F3F5F7", ec=BORDER, badge_c="#4F6375")

    draw_rbox(ax, 1.90, 0.30, 4.38, 1.06, fc=ASSET_BG, ec=BORDER_DARK, lw=1.15, r=0.09, zorder=3)
    ax.text(4.09, 1.16, "只读冻结模型与五类正常特征库（离线构建）", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=STEEL_DARK, zorder=4)
    ax.text(4.09, 0.67,
            "WideResNet50-2 骨干权重（PyTorch / ONNX 双格式）\n"
            "五类解耦 bank.npy（10% 核心集）与 SHA-256 校验\n"
            "开发集参考阈值配置（reference_thresholds.json）",
            ha="center", va="center", fontsize=6.95, color=TEXT_SUB, linespacing=1.34, zorder=4)

    draw_rbox(ax, 6.46, 0.30, 4.42, 1.06, fc=DB_BG, ec=DB_BORDER, lw=1.15, r=0.09, zorder=3)
    ax.text(8.67, 1.16, "检测结果分离式持久化存储（事务协同 + 补偿清理）", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color=DB_DARK, zorder=4)
    ax.text(8.67, 0.67,
            "SQLite（默认 WAL 模式 · 复合索引 idx_detections_cat_time）\n"
            "物理记录 protocol / backend / threshold / result 元数据\n"
            "本地四类 PNG（original / crop / heatmap / overlay，同 ID）",
            ha="center", va="center", fontsize=6.95, color=TEXT_SUB, linespacing=1.34, zorder=4)

    # ---- Inter-tier connectors ----
    draw_arrow(ax, (3.76, 5.15), (3.76, 4.78), style="<|-|>", color=ARROW_COL, lw=1.35, mutation=10)
    ax.text(3.86, 4.965, "HTTP / JSON（检测请求与结果）", ha="left", va="center", fontsize=7.1, color=ARROW_COL)
    draw_arrow(ax, (7.04, 5.15), (7.04, 4.78), style="<|-|>", color=ARROW_COL, lw=1.35, mutation=10)
    ax.text(7.14, 4.965, "筛选 / CSV / 删除", ha="left", va="center", fontsize=7.1, color=ARROW_COL)
    draw_arrow(ax, (9.67, 5.15), (9.67, 4.78), style="<|-|>", color=ARROW_COL, lw=1.35, mutation=10)
    ax.text(9.77, 4.965, "资产查询", ha="left", va="center", fontsize=7.1, color=ARROW_COL)

    draw_arrow(ax, (3.76, 3.58), (3.76, 3.20), style="<|-|>", color=ARROW_COL, lw=1.35, mutation=10)
    ax.text(3.86, 3.39, "调度单图 / 批量检测任务并回传分数与四图", ha="left", va="center", fontsize=7.1, color=ARROW_COL)

    # Clean right-edge bypass corridor from Tier 2 Service Layer to Tier 4 Persistence Layer
    corridor_x = 11.42
    ax.plot([11.05, corridor_x, corridor_x, 11.07], [4.18, 4.18, 0.83, 0.83], color=DB_DARK, lw=1.3, zorder=3)
    draw_arrow(ax, (11.24, 0.83), (11.05, 0.83), color=DB_DARK, lw=1.3, mutation=10, zorder=4)
    draw_arrow(ax, (11.24, 4.18), (11.05, 4.18), color=DB_DARK, lw=1.3, mutation=10, zorder=4)
    ax.text(corridor_x, 2.52, "历史查询\nCSV 导出\n连带删除", ha="center", va="center", fontsize=6.7, color=DB_DARK,
            linespacing=1.25, zorder=6,
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=DB_BORDER, lw=0.85))

    # Tier 3 <-> Tier 4
    draw_arrow(ax, (4.09, 1.48), (4.09, 1.85), style="-|>", color=STEEL_DARK, lw=1.35, mutation=10)
    ax.text(4.20, 1.665, "按类只读加载骨干与特征库", ha="left", va="center", fontsize=7.1, color=STEEL_DARK)

    draw_arrow(ax, (8.67, 1.85), (8.67, 1.48), style="-|>", color=DB_DARK, lw=1.35, mutation=10)
    ax.text(8.78, 1.665, "原子写入元数据与四类 PNG", ha="left", va="center", fontsize=7.1, color=DB_DARK)

    out = OUT_DIR / "fig4_1_system_architecture.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out}")


def build_fig4_2():
    fig, ax = plt.subplots(figsize=(11.6, 5.85), dpi=300)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0, 5.85)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def draw_step(x, y, w, h, step_no, title, body, header_c=STEEL, bg=CARD_BG, ec=BORDER_DARK, body_fs=7.1):
        draw_rbox(ax, x, y, w, h, fc=bg, ec=ec, lw=1.25, r=0.11, zorder=2)
        hh = 0.40
        draw_rbox(ax, x, y + h - hh, w, hh, fc=header_c, ec=header_c, lw=0.8, r=0.10, zorder=3)
        ax.add_patch(FancyBboxPatch((x, y + h - hh), w, hh * 0.45, boxstyle="square,pad=0", fc=header_c, ec="none", zorder=3))
        ax.text(x + w / 2, y + h - hh / 2, f"{step_no}  {title}", ha="center", va="center",
                fontsize=8.3, fontweight="bold", color="#FFFFFF", zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2, body, ha="center", va="center",
                fontsize=body_fs, color=TEXT_MAIN, linespacing=1.38, zorder=4)

    def draw_fail_branch(cx, y_top, y_bot, label, bw=None):
        ax.plot([cx, cx], [y_top, y_bot + 0.34], color=FAIL_COL, lw=1.2, ls=(0, (3.5, 2.5)), zorder=3)
        ax.add_patch(Circle((cx, y_bot + 0.34), radius=0.055, facecolor="#FFFFFF", edgecolor=FAIL_COL, lw=1.25, zorder=4))
        if bw is None:
            bw = max(1.75, len(label.split("\n")[0]) * 0.145)
        draw_rbox(ax, cx - bw / 2, y_bot - 0.18, bw, 0.46, fc=FAIL_BG, ec="#D8A0A0", lw=0.95, r=0.08, zorder=3)
        ax.text(cx, y_bot + 0.05, label, ha="center", va="center", fontsize=6.9, color=FAIL_COL, linespacing=1.26, zorder=4)

    # ---- Top Row: 5 sequential steps (y = 3.96 .. 5.60) ----
    top_y = 3.96
    top_h = 1.62
    steps = [
        (0.20, 1.88, "1", "用户提交", "选择类别、检测模式\n推理后端与可选阈值\n上传单图 / 批量队列"),
        (2.38, 1.94, "2", "输入校验与解码", "格式 / 体积 / 像素检查\n单帧多帧与 MIME 拦截\nEXIF 自动转正 · RGB"),
        (4.62, 1.94, "3", "调度与引擎就绪", "单工作线程串行排队\n按类复用只读特征库\n就绪 ONNX / PyTorch"),
        (6.86, 2.12, "4", "双模式预处理", "标准中心裁剪 224×224\n（center224）\n或重叠四窗口 256×256\n（four_window_agg2）"),
        (9.28, 2.02, "5", "推理与阈值渲染", "ONNX / PyTorch 推理\nFAISS 检索 / Agg-2 融合\n可选参考阈值判定\n生成分数与四类 PNG"),
    ]
    for sx, sw, sno, stitle, sbody in steps:
        draw_step(sx, top_y, sw, top_h, sno, stitle, sbody,
                  header_c=STEEL_DARK if sno in ("4", "5") else STEEL)

    for i in range(len(steps) - 1):
        x1 = steps[i][0] + steps[i][1]
        x2 = steps[i + 1][0]
        draw_arrow(ax, (x1 + 0.02, top_y + top_h * 0.46), (x2 - 0.02, top_y + top_h * 0.46),
                   color=ARROW_COL, lw=1.45, mutation=11)

    draw_fail_branch(2.38 + 1.94 / 2, top_y, 3.08, "输入无效或越界\n返回 HTTP 400 / 422", bw=1.92)
    draw_fail_branch(4.62 + 1.94 / 2, top_y, 3.08, "资产缺失或加载失败\n返回 HTTP 500 / 503", bw=1.96)
    draw_fail_branch(9.28 + 2.02 / 2 - 0.10, top_y, 3.08, "推理或数值异常\n返回 HTTP 500", bw=1.78)

    # Serpentine connector from Step 5 right to Step 6 right
    ax.plot([11.30, 11.46, 11.46], [top_y + top_h * 0.46, top_y + top_h * 0.46, 1.72], color=ARROW_COL, lw=1.45, zorder=3)
    draw_arrow(ax, (11.46, 1.72), (10.98, 1.72), color=ARROW_COL, lw=1.45, mutation=11)

    # ---- Bottom Row (Right -> Left): Step 6 Persistence & Step 7 UI Render ----
    bot_y = 0.92
    bot_h = 1.62

    # Step 6 container (x=5.90 .. 10.98, w=5.08)
    draw_rbox(ax, 5.90, bot_y, 5.08, bot_h, fc=DB_BG, ec=DB_BORDER, lw=1.35, r=0.12, zorder=2)
    draw_rbox(ax, 5.90, bot_y + bot_h - 0.40, 5.08, 0.40, fc=DB_DARK, ec=DB_DARK, lw=0.8, r=0.10, zorder=3)
    ax.add_patch(FancyBboxPatch((5.90, bot_y + bot_h - 0.40), 5.08, 0.18, boxstyle="square,pad=0", fc=DB_DARK, ec="none", zorder=3))
    ax.text(5.90 + 5.08 / 2, bot_y + bot_h - 0.20, "6  保存检测结果（SQLite WAL 与四类 PNG 事务协同写入）",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=4)

    draw_rbox(ax, 6.08, bot_y + 0.14, 2.34, 0.96, fc=CARD_BG, ec=DB_BORDER, lw=1.0, r=0.08, zorder=3)
    ax.text(6.08 + 1.17, bot_y + 0.89, "SQLite (WAL + 复合索引)", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=DB_DARK, zorder=4)
    ax.text(6.08 + 1.17, bot_y + 0.45, "写入 score / result / threshold\nprotocol · backend · bank_sha256",
            ha="center", va="center", fontsize=6.9, color=TEXT_SUB, linespacing=1.34, zorder=4)

    draw_rbox(ax, 8.58, bot_y + 0.14, 2.22, 0.96, fc=CARD_BG, ec=DB_BORDER, lw=1.0, r=0.08, zorder=3)
    ax.text(8.58 + 1.11, bot_y + 0.89, "四类 PNG（同一记录 ID）", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=DB_DARK, zorder=4)
    ax.text(8.58 + 1.11, bot_y + 0.45, "original · crop · heatmap · overlay\n独占写盘（xb）防覆盖",
            ha="center", va="center", fontsize=6.9, color=TEXT_SUB, linespacing=1.34, zorder=4)

    draw_fail_branch(8.44, bot_y, 0.22, "写盘或入库失败：事务自动回滚 + 补偿清理已写 PNG（零孤儿文件）", bw=5.08)

    # Arrow from Step 6 -> Step 7
    draw_arrow(ax, (5.88, bot_y + bot_h * 0.46), (4.86, bot_y + bot_h * 0.46), color=ARROW_COL, lw=1.5, mutation=12)
    ax.text(5.37, bot_y + bot_h * 0.46 + 0.22, "事务提交后", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=ARROW_COL)

    # Step 7: UI 回显 (x=0.20 .. 4.84, w=4.64)
    draw_step(
        0.20, bot_y, 4.64, bot_h,
        "7", "页面回显与工作台交互",
        "分数与可选参考阈值复核提示（normal / 建议复核 / uncalibrated）\n"
        "2×2 大图视图（原图 / 输入 / 热图 / 叠加）与不透明度 / 灯箱放大\n"
        "批量队列按分数降序置顶；支持历史三维筛选、CSV 导出与连带删除",
        header_c=STEEL_DARK, bg=STEEL_LIGHT, ec=BORDER_DARK, body_fs=6.85,
    )

    # Bottom-left legend
    ax.plot([0.24, 0.70], [0.34, 0.34], color=ARROW_COL, lw=1.45)
    draw_arrow(ax, (0.60, 0.34), (0.76, 0.34), color=ARROW_COL, lw=1.45, mutation=9)
    ax.text(0.84, 0.34, "正常执行路径", ha="left", va="center", fontsize=7.4, color=TEXT_MAIN)

    ax.plot([2.15, 2.63], [0.34, 0.34], color=FAIL_COL, lw=1.25, ls=(0, (3.5, 2.5)))
    ax.add_patch(Circle((2.65, 0.34), radius=0.05, facecolor="#FFFFFF", edgecolor=FAIL_COL, lw=1.25, zorder=4))
    ax.text(2.79, 0.34, "失败分支（明确状态码提示，不遗留脏数据）", ha="left", va="center", fontsize=7.4, color=FAIL_COL)

    out = OUT_DIR / "fig4_2_detection_workflow.png"
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    build_fig4_1()
    build_fig4_2()
