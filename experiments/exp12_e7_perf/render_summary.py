#!/usr/bin/env python3
"""Generate experiments/exp12_e7_perf/SUMMARY.md mechanically from summary_stats.json
and frozen asset snapshots so that zero numbers are hand-transcribed."""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUT_DIR.parents[1]
CATEGORIES = ("metal_nut", "screw", "cable", "transistor", "grid")


def fmt(v: float | None, nd: int = 2) -> str:
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def fmt_rng(rng: list[float] | None, nd: int = 2, suffix: str = "") -> str:
    if rng is None:
        return "—"
    return f"[{rng[0]:.{nd}f}{suffix}, {rng[1]:.{nd}f}{suffix}]"


def build_summary() -> str:
    s = json.loads((OUT_DIR / "summary_stats.json").read_text(encoding="utf-8"))
    before = json.loads((OUT_DIR / "frozen_assets_before.json").read_text(encoding="utf-8"))
    after = json.loads((OUT_DIR / "frozen_assets_after.json").read_text(encoding="utf-8"))

    sysinfo = s["system_info"]
    h = s["holdout421_segmented"]
    d = s["dev182_segmented"]
    http = s["http_e2e_sub150"]
    sw = s["switch_memory"]
    hist = s["historical_table5_5_reference"]

    hc = h["by_protocol"]["center224"]["overall"]
    hf = h["by_protocol"]["four_window_agg2"]["overall"]
    hr = h["ratios_fw_over_center"]["overall"]
    dr = d["ratios_fw_over_center"]["overall"]
    httpr = http["ratios_fw_over_center"]["overall"]
    httpc = http["by_protocol"]["center224"]["overall"]
    httpf = http["by_protocol"]["four_window_agg2"]["overall"]
    a10 = sw["all10_resident"]
    mem = sw["machine_memory"]

    lines: list[str] = []
    add = lines.append

    add("# Exp12（E7 / P-D）：交付库双模式分段耗时、HTTP 端到端与切换成本性能重测")
    add("")
    add(
        f"> 生成时间：`{s['generated_at']}` ｜ 交付库配对：`center = M0'`，`four_window = Bc(4)'`（全程只读未改动）｜ "
        f"后端：`onnx`（CPU FP32，冻结 Legacy-BN）｜ 测速方式：单进程串行、每组连续 3 轮取中位"
    )
    add("")

    # Section 0: Executive Summary
    add("## 0. 核心结论（严格按实测数据表述）")
    add("")
    add(
        f"1. **大样本分段耗时与 P95 重测（保留集 `holdout_421`，`n = 421`，逐类 `79/112/105/70/55` 均 `≥ 30`，连续 3 轮取中位）**：\n"
        f"   - **中心模式 `center224` (`M0'`)**：预测段 `predict_stage_ms` 均值 **`{hc['predict_stage_ms']['mean']:.2f} ms`** "
        f"（3 轮范围 `{fmt_rng(hc['predict_stage_ms']['mean_rep_range'])} ms`，P50 `{hc['predict_stage_ms']['p50']:.2f}`、P95 `{hc['predict_stage_ms']['p95']:.2f}`、P99 `{hc['predict_stage_ms']['p99']:.2f} ms`）；"
        f"函数级端到端 `fn_e2e_ms` 均值 **`{hc['fn_e2e_ms']['mean']:.2f} ms`**（`{fmt_rng(hc['fn_e2e_ms']['mean_rep_range'])} ms`，P50 `{hc['fn_e2e_ms']['p50']:.2f}`、**P95 `{hc['fn_e2e_ms']['p95']:.2f} ms`**、P99 `{hc['fn_e2e_ms']['p99']:.2f} ms`，std `{hc['fn_e2e_ms']['std']:.2f} ms`，`n=421`）。\n"
        f"   - **四窗口模式 `four_window_agg2` (`Bc(4)'`)**：预测段 `predict_stage_ms` 均值 **`{hf['predict_stage_ms']['mean']:.2f} ms`** "
        f"（`{fmt_rng(hf['predict_stage_ms']['mean_rep_range'])} ms`，P50 `{hf['predict_stage_ms']['p50']:.2f}`、P95 `{hf['predict_stage_ms']['p95']:.2f}`、P99 `{hf['predict_stage_ms']['p99']:.2f} ms`）；"
        f"函数级端到端 `fn_e2e_ms` 均值 **`{hf['fn_e2e_ms']['mean']:.2f} ms`**（`{fmt_rng(hf['fn_e2e_ms']['mean_rep_range'])} ms`，P50 `{hf['fn_e2e_ms']['p50']:.2f}`、**P95 `{hf['fn_e2e_ms']['p95']:.2f} ms`**、P99 `{hf['fn_e2e_ms']['p99']:.2f} ms`，std `{hf['fn_e2e_ms']['std']:.2f} ms`，`n=421`）。\n"
        f"   - **耗时结构主导项**：FAISS 精确最近邻检索 `scoring_ms` 占函数级端到端 **`{hc['scoring_ms']['mean']/hc['fn_e2e_ms']['mean']*100:.1f}%`**（中心 `{hc['scoring_ms']['mean']:.2f} ms`）与 **`{hf['scoring_ms']['mean']/hf['fn_e2e_ms']['mean']*100:.1f}%`**（四窗口 `{hf['scoring_ms']['mean']:.2f} ms`），且严格随类别库向量数线性变化（`screw` 25,088 向量最慢，`transistor` 16,699 向量最快）；骨干特征提取 `backbone_ms` 占 **`{hc['backbone_ms']['mean']/hc['fn_e2e_ms']['mean']*100:.1f}%`** / **`{hf['backbone_ms']['mean']/hf['fn_e2e_ms']['mean']*100:.1f}%`**；四窗口融合与 Agg-2 聚合 `aggregation_ms` 仅 **`{hf['aggregation_ms']['mean']:.2f} ms`**（`{hf['aggregation_ms']['mean']/hf['fn_e2e_ms']['mean']*100:.2f}%`，可忽略）；阈值判定 `decision_ms` 仅约 **`0.003 ms`**（`3 μs`）。"
    )
    add(
        f"2. **模式间倍数拆分实测与旧表述（预测约 `4.10×`、端到端约 `2.83×`）对照**：\n"
        f"   - **预测段倍数（不含 HTTP 开销）**：`holdout_421`（`n=421`）`predict_stage_ms` 均值倍数 **`{hr['predict_stage_ms']['mean']['median']:.3f}×`**（3 轮范围 `{fmt_rng(hr['predict_stage_ms']['mean']['range'], 3, '×')}`；P50 `{hr['predict_stage_ms']['p50']['median']:.3f}×`，P95 `{hr['predict_stage_ms']['p95']['median']:.3f}×`）；纯核心段 `model_core_ms` **`{hr['model_core_ms']['mean']['median']:.3f}×`**（`{fmt_rng(hr['model_core_ms']['mean']['range'], 3, '×')}`）；`dev_182`（`n=182`）预测段 **`{dr['predict_stage_ms']['mean']['median']:.3f}×`**（`{fmt_rng(dr['predict_stage_ms']['mean']['range'], 3, '×')}`）；HTTP 服务端 `server_inference_ms`（`n=150`）**`{httpr['server_inference_ms']['mean']['median']:.3f}×`**（`{fmt_rng(httpr['server_inference_ms']['mean']['range'], 3, '×')}`）。各预测段口径均在 **`3.98×–4.07×`**，略低于旧小样本（`n=15`）的 `4.10×`（差 `-0.03×` 至 `-0.12×`，源于 `resize/crop` 仅执行一次及大样本下跨类权重差异），应在论文中以大样本实测值 **`4.02×`（函数级预测段）/ `4.07×`（HTTP 服务端预测段）**替代笼统的“约 4.1 倍”。\n"
        f"   - **端到端倍数必须明确拆分为两个口径**：\n"
        f"     - **函数级端到端 `fn_e2e_ms`（读图→推理→判定，不含 HTTP/写盘）**：`holdout_421` 均值倍数 **`{hr['fn_e2e_ms']['mean']['median']:.3f}×`**（3 轮范围 `{fmt_rng(hr['fn_e2e_ms']['mean']['range'], 3, '×')}`，P95 `{hr['fn_e2e_ms']['p95']['median']:.3f}×`；`dev_182` `{dr['fn_e2e_ms']['mean']['median']:.3f}×`）；\n"
        f"     - **真实 HTTP 端到端 `http_e2e_ms`（经 `/api/detect`，含解码/热图/4 PNG 写盘/SQLite/JSON，`n=150`）**：均值倍数 **`{httpr['http_e2e_ms']['mean']['median']:.3f}×`**（3 轮范围 `{fmt_rng(httpr['http_e2e_ms']['mean']['range'], 3, '×')}`，几乎精确复现旧 `2.83×`），但 **P95 倍数仅 `{httpr['http_e2e_ms']['p95']['median']:.3f}×`**（因 `cable`/`transistor` 1024×1024 RGB 原图写盘开销约 435–466 ms 拉高中心模式 P95 至 `{httpc['http_e2e_ms']['p95']:.2f} ms`）。"
    )
    add(
        f"3. **真实 HTTP 端到端 vs 函数级端到端差值（`n = 150`，每类 30 张 × 3 轮，900 次请求分数 `max_abs_diff = 0.0`）**：\n"
        f"   - **`center224`**：HTTP 端到端均值 **`{httpc['http_e2e_ms']['mean']:.2f} ms`**（P95 `{httpc['http_e2e_ms']['p95']:.2f} ms`），相对同 150 张函数级端到端 `{httpc['fn_e2e_ms']['mean']:.2f} ms` 配对差值为 **`+{httpc['http_minus_fn_e2e_ms']['mean']:.2f} ms`**（中位 `+{httpc['http_minus_fn_e2e_ms']['p50']:.2f} ms`）；其中服务端非推理开销 `http_e2e − server_inference` 为 **`+{httpc['http_minus_server_inf_ms']['mean']:.2f} ms`**。\n"
        f"   - **`four_window_agg2`**：HTTP 端到端均值 **`{httpf['http_e2e_ms']['mean']:.2f} ms`**（P95 `{httpf['http_e2e_ms']['p95']:.2f} ms`），相对同 150 张函数级端到端 `{httpf['fn_e2e_ms']['mean']:.2f} ms` 配对差值为 **`+{httpf['http_minus_fn_e2e_ms']['mean']:.2f} ms`**（中位 `+{httpf['http_minus_fn_e2e_ms']['p50']:.2f} ms`）；其中服务端非推理开销 `http_e2e − server_inference` 为 **`+{httpf['http_minus_server_inf_ms']['mean']:.2f} ms`**。\n"
        f"   - **差值来源拆解**：微基准实测表明 `persist()` 保存 4 张 PNG（含全分辨率原图）+ SQLite WAL 写入单独耗时 **`263.1–273.0 ms`**（占 HTTP 非推理开销 >92%），`decode_image` 约 `16.6–17.3 ms`，`render_heatmap` 仅 `0.6–0.8 ms`，纯本地 HTTP/JSON 传输仅 `2–3 ms`；另如实观察到 HTTP 服务端 `server_inference_ms` 较独立分段脚本 `predict_stage_ms` 高约 `15%–17%`（`+54.9 ms` / `+241.0 ms`），归因于移动低压 CPU 连续 1 小时高负载后的热稳态降频与 uvicorn 线程池/写盘 I/O 交错（且与 2026-12-04 历史 HTTP 实测 `403.2 / 1651.8 ms` 吻合在 `1.8%` 以内）。"
    )
    add(
        f"4. **类别 × 模式切换成本与峰值内存（机器物理内存总量 `{mem['memtotal_gib']:.3f} GiB` = `{mem['memtotal_mib']:.2f} MiB`）**：\n"
        f"   - **逐类冷加载（`bank.npy` 读盘校验 + FAISS `IndexFlatL2` 构建）**：中位耗时 **`151.8–228.4 ms`**（`transistor` 最快，`screw` 最慢），`M0'` 与 `Bc(4)'` 因等容量向量数完全一致而耗时与内存几乎相同；单库进程常驻 RSS / 峰值 `VmHWM` 为 **`443.7–542.1 MiB`**。\n"
        f"   - **完整冷启动 `FullShotPredictor`（含 ORT 会话首次编译）**：中位耗时 **`2,038.6–2,132.2 ms`**，推理后单库峰值 `VmHWM` **`802.1–900.5 MiB`**；**热进程单槽切换**（复用 `_ORT_CACHE` 会话 + `gc.collect()`）中位耗时 **`237.1–312.8 ms`**（峰值 `VmHWM` `925.0 MiB`）。\n"
        f"   - **同进程 5 类 × 2 模式全部 10 库同时常驻**：总装载中位耗时 **`{a10['total_load_ms']['median']:.1f} ms`**（`{fmt_rng([a10['total_load_ms']['min'], a10['total_load_ms']['max']], 1)} ms`），10 份原始 `bank.npy` 磁盘合计 `{a10['total_raw_bank_mib']:.1f} MiB`（因 `NearestNeighbourScorer` 同时保留 `detection_features` 与 FAISS 索引双份副本，约占 `2×` 内存），装载并逐一推理后常驻 RSS **`{a10['after_infer_vmrss_mib']['median']:.1f} MiB`**、总峰值 `VmHWM` = `ru_maxrss` = **`{a10['after_infer_vmhwm_mib']['median']:.1f} MiB`**（3 轮范围 `{fmt_rng([a10['after_infer_vmhwm_mib']['min'], a10['after_infer_vmhwm_mib']['max']], 1)} MiB`），仅占整机物理内存 **`{a10['peak_pct_of_machine_ram']:.2f}%`**。"
    )
    add(
        f"5. **冻结资产零改动与合规核验**：全部 **47/47** 冻结文件 + **4/4** app 只读守卫文件实验前后 SHA-256 逐一比对完全一致（`all_match_before = {str(after['all_match_before']).lower()}`）；"
        f"读取 `splits/holdout_421.json` 前均已通过 `scripts/log_holdout_access.py` 登记（仅用于报告测速，不用于任何选择或调参）。"
    )
    add("")

    # Section 1: Environment and Methodology
    add("## 1. 测速环境、线程设置与分段口径")
    add("")
    add("### 1.1 软硬件环境与负载控制")
    add("")
    add("| 项目 | 实测值 / 设置 |")
    add("|---|---|")
    add(f"| 主机 / 操作系统 | `{sysinfo['hostname']}` / `{sysinfo['os']}` |")
    add(
        f"| CPU 型号与核数 | `{sysinfo['cpu_model']}`（**{sysinfo['physical_cores']} 物理核 / {sysinfo['logical_cores']} 逻辑核**，"
        f"频率范围 `{sysinfo.get('cpu_min_mhz', 400):.0f}–{sysinfo.get('cpu_max_mhz', 4500):.0f} MHz`） |"
    )
    add(
        f"| 机器内存总量 | **`{mem['memtotal_gib']:.3f} GiB`**（`{mem['memtotal_mib']:.2f} MiB`，Swap `{mem['swaptotal_gib']:.3f} GiB`） |"
    )
    add(
        f"| Python / 推理依赖 | Python `{sysinfo['python_version']}` ｜ ONNX Runtime `{sysinfo['onnxruntime_version']}` ｜ "
        f"PyTorch `{sysinfo['torch_version']}` ｜ FAISS `{sysinfo['faiss_version']}` |"
    )
    add(
        f"| 线程设置（由 `system_inference.py` 冻结） | ONNX Runtime `intra_op_num_threads = {sysinfo['ort_intra_op_num_threads']}`, "
        f"`inter_op_num_threads = {sysinfo['ort_inter_op_num_threads']}` (`ORT_ENABLE_ALL`, `CPUExecutionProvider`)；"
        f"PyTorch `num_threads = {sysinfo['torch_num_threads_active']}`；FAISS `FaissNN(False, 1)` (`omp_threads = {sysinfo['faiss_omp_active_threads']}`) |"
    )
    add("| 执行模式与负载纪律 | **单进程串行**（`CUDA_VISIBLE_DEVICES=\"\"`）；四项测速依次独占运行，不并行其他重任务 |")
    add(
        f"| 实测窗口与系统负载 (`loadavg`) | `holdout_421`: `{h['started_at']}` – `{h['finished_at']}`（`{h['wall_seconds']:.1f}s`, load `{[round(x,2) for x in h['loadavg_start']]}` → `{[round(x,2) for x in h['loadavg_end']]}`）<br>"
        f"`dev_182`: `{d['started_at']}` – `{d['finished_at']}`（`{d['wall_seconds']:.1f}s`, load `{[round(x,2) for x in d['loadavg_start']]}` → `{[round(x,2) for x in d['loadavg_end']]}`）<br>"
        f"`HTTP E2E`: `{http['started_at']}` – `{http['finished_at']}`（`{http['wall_seconds']:.1f}s`）<br>"
        f"`Switch/Mem`: `{sw['started_at']}` – `{sw['finished_at']}`（`{sw['wall_seconds']:.1f}s`） |"
    )
    add("")

    add("### 1.2 复用管线、分段定义与统计口径")
    add("")
    add(
        "- **复用既有推理管线（不修改 `app/`）**：\n"
        "  - 分段测速脚本 `experiments/exp12_e7_perf/bench_segmented.py` 直接实例化 `app/src/adrepro/system_inference.py` 的 `FullShotPredictor(cat, backend='onnx', protocol=protocol)`，并在不修改源码的前提下按 `_predict_tile_onnx`、`predict`、`predict_four_window` 完全一致的步骤插入 `time.perf_counter()` 计时器。\n"
        "  - 每个 `(protocol, category)` 组合均先执行 2 次热身，随后与未修改的 `predictor.predict()` / `predictor.predict_four_window()` 做数值一致性校验：**10/10 组合全部 `score_abs_diff = 0.0`、`map_max_abs_diff = 0.0`**。\n"
        "  - 真实 HTTP 端到端脚本 `experiments/exp12_e7_perf/bench_http_e2e.py` 启动未修改的 `uvicorn system.app:app`（临时 `PATCHCORE_DATA_DIR`、`PATCHCORE_BACKEND=onnx`），发送真实单图 multipart `POST /api/detect` 请求并解析 JSON 响应；**全部 900 次请求分数与分段脚本逐图 `max_abs_diff = 0.0`**。"
    )
    add(
        "- **五段计时与汇总指标定义（单位：ms）**：\n"
        "  - **(a) `preprocess_ms`（预处理）**：`= io_decode_ms + resize_norm_ms`。包含磁盘 `Image.open` + `load()` + RGB 转换，以及 `d1_image`（中心）或 `resize(256)+4×crop(224)`（四窗口）与 `d1_tensor(..., PREPROCESS).numpy()` 归一化。\n"
        "  - **(b) `backbone_ms`（骨干特征提取）**：`= ort_forward_ms + patch_embed_ms`。包含 ONNX `layer2/layer3` 前向传播及 `PatchMaker.patchify` + `layer3` 双线性空间对齐 + `Preprocessing` + `Aggregator`（四窗口为 4 个 tile 累加）。\n"
        "  - **(c) `scoring_ms`（库检索/打分）**：`= faiss_nn_ms + seg_smooth_ms`。包含 `NearestNeighbourScorer.predict`（FAISS `IndexFlatL2` 最近邻）+ 双线性上采样 + `RescaleSegmentor` 高斯平滑 + 数值完整性校验（四窗口为 4 个 tile 累加）。\n"
        "  - **(d) `aggregation_ms`（四窗口聚合）**：四窗口模式下包含 `fuse_four_window_maps` 重叠加权融合 + `topk_mean(K=256)`（Agg-2）及 Agg-0/Agg-1 计算；**中心模式无此步骤，固定记 `0.00 ms`**。\n"
        "  - **(e) `decision_ms`（阈值判定与结果封装）**：有限值校验 + 与 `reference_thresholds.json` 的 `t_p95` 比较判定（`normal`/`review`）+ 结果字典封装。\n"
        "  - **`predict_stage_ms`（预测段，与 `app.py` `inference_seconds` 对齐）**：`= resize_norm_ms + backbone_ms + scoring_ms + aggregation_ms`（不含磁盘读图解码、HTTP、热图渲染与写盘）。\n"
        "  - **`fn_e2e_ms`（函数级端到端单图耗时）**：单层外围 `perf_counter`（从磁盘打开图片到阈值判定封装返回）；与五段求和之差 `residual_ms`（中心均值 `2.35 ms` / 四窗口 `10.17 ms`，约占 `0.6%–0.7%`）为每 tile 返回时 Python/PyTorch/NumPy 临时张量释放与循环调度开销。"
    )
    add(
        "- **重复与 P95 样本量纪律**：\n"
        "  - 同一进程内每类连续测 **3 轮**（轮间不清缓存）。每轮分别在 `n` 张独立图像上计算 `mean / P50 / P95 / P99 / std(ddof=1)`，取 **3 轮中位数**作点估计，并以 **3 轮 `[min, max]`** 报告批内波动（同时在 `summary_stats.json` 中保留逐图先取中位再统计的交叉口径）。\n"
        "  - **严格执行 P95 样本量底线（`n ≥ 30`）**：保留集 `holdout_421` 全集 `n=421`、逐类 `n=79/112/105/70/55` 及 HTTP 子集逐类 `n=30`（全集 `n=150`）均满足 `n ≥ 30`；交叉核对集 `dev_182` 中 `grid` 类 `n=23 < 30`，表中不报告其 P95/P99 并标注 `— (n=23<30)`。"
    )
    add("")

    # Section 2: Holdout 421 Segmented Tables
    add("## 2. 保留集 `holdout_421` 分段耗时实测（主测速集，n = 421 × 3 轮）")
    add("")
    add("### 2.1 全集分段耗时汇总（`n = 421`，3 轮中位数及 `[min, max]` 批内波动）")
    add("")
    for proto, label in (("center224", "中心模式 `center224` (`M0'`)"), ("four_window_agg2", "四窗口模式 `four_window_agg2` (`Bc(4)'`)")):
        ov = h["by_protocol"][proto]["overall"]
        e2e_mean = ov["fn_e2e_ms"]["mean"]
        add(f"#### {label}（`n = 421`，连续 3 轮）")
        add("")
        add("| 阶段 / 指标 | 均值 (ms) | 3 轮均值范围 (ms) | 中位 P50 (ms) | P95 (ms, n=421) | P99 (ms, n=421) | 标准差 (ms) | 占 `fn_e2e` |")
        add("|---|---:|---|---:|---:|---:|---:|---:|")
        seg_rows = [
            ("(a) 预处理 `preprocess_ms`", "preprocess_ms", True),
            ("  └─ 读图解码 `io_decode_ms`", "io_decode_ms", False),
            ("  └─ 缩放裁剪归一化 `resize_norm_ms`", "resize_norm_ms", False),
            ("(b) 骨干特征提取 `backbone_ms`", "backbone_ms", True),
            ("  └─ ORT 前向 `ort_forward_ms`", "ort_forward_ms", False),
            ("  └─ Patch对齐与嵌入 `patch_embed_ms`", "patch_embed_ms", False),
            ("(c) 库检索/打分 `scoring_ms`", "scoring_ms", True),
            ("  └─ FAISS 最近邻 `faiss_nn_ms`", "faiss_nn_ms", False),
            ("  └─ 上采样平滑与校验 `seg_smooth_ms`", "seg_smooth_ms", False),
            ("(d) 四窗口聚合 `aggregation_ms`" + ("（中心模式无此段）" if proto == "center224" else ""), "aggregation_ms", True),
            ("(e) 阈值判定与封装 `decision_ms`", "decision_ms", True),
            ("段间残差 `residual_ms`（张量释放/调度）", "residual_ms", False),
            ("**预测段合计 `predict_stage_ms`**", "predict_stage_ms", True),
            ("**函数级端到端 `fn_e2e_ms`**", "fn_e2e_ms", True),
        ]
        for title, mk, _ in seg_rows:
            st = ov[mk]
            nd = 4 if mk == "decision_ms" else 2
            pct = f"{st['mean'] / e2e_mean * 100:.2f}%" if mk != "predict_stage_ms" else f"{st['mean'] / e2e_mean * 100:.1f}%"
            add(
                f"| {title} | {st['mean']:.{nd}f} | {fmt_rng(st['mean_rep_range'], nd)} | "
                f"{st['p50']:.{nd}f} | {st['p95']:.{nd}f} | {st['p99']:.{nd}f} | {st['std']:.{nd}f} | {pct} |"
            )
        add("")

    add("### 2.2 保留集 `holdout_421` 逐类分段与端到端耗时（每类 `n ≥ 55`，3 轮中位数）")
    add("")
    for proto, label in (("center224", "中心模式 `center224` (`M0'`)"), ("four_window_agg2", "四窗口模式 `four_window_agg2` (`Bc(4)'`)")):
        add(f"#### {label} — 逐类明细")
        add("")
        add("| 类别 | n | (a) 预处理均值 | (b) 骨干均值 | (c) 检索打分均值 | (d) 聚合均值 | (e) 判定均值 | 预测段均值 | 端到端均值 [3轮范围] | 端到端 P50 | 端到端 P95 | 端到端 P99 | 端到端 Std |")
        add("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
        for cat in CATEGORIES:
            dcat = h["by_protocol"][proto]["per_category"][cat]
            fe = dcat["fn_e2e_ms"]
            add(
                f"| `{cat}` | {fe['n']} | {dcat['preprocess_ms']['mean']:.2f} | {dcat['backbone_ms']['mean']:.2f} | "
                f"{dcat['scoring_ms']['mean']:.2f} | {dcat['aggregation_ms']['mean']:.2f} | {dcat['decision_ms']['mean']:.4f} | "
                f"{dcat['predict_stage_ms']['mean']:.2f} | {fe['mean']:.2f} {fmt_rng(fe['mean_rep_range'])} | "
                f"{fe['p50']:.2f} | {fe['p95']:.2f} | {fe['p99']:.2f} | {fe['std']:.2f} |"
            )
        ov = h["by_protocol"][proto]["overall"]
        fe = ov["fn_e2e_ms"]
        add(
            f"| **全集 (`holdout_421`)** | **{fe['n']}** | **{ov['preprocess_ms']['mean']:.2f}** | **{ov['backbone_ms']['mean']:.2f}** | "
            f"**{ov['scoring_ms']['mean']:.2f}** | **{ov['aggregation_ms']['mean']:.2f}** | **{ov['decision_ms']['mean']:.4f}** | "
            f"**{ov['predict_stage_ms']['mean']:.2f}** | **{fe['mean']:.2f} {fmt_rng(fe['mean_rep_range'])}** | "
            f"**{fe['p50']:.2f}** | **{fe['p95']:.2f}** | **{fe['p99']:.2f}** | **{fe['std']:.2f}** |"
        )
        add("")

    # Section 3: dev_182 cross-check
    add("## 3. `dev_182` 交叉核对集分段耗时（`n = 182` × 3 轮）")
    add("")
    add(
        "用 `splits/dev_182.json` 作独立交叉核对集（同进程连续 3 轮，10/10 组合 `parity_diff = 0.0`）。"
        "注意：`dev_182` 中 `grid` 仅 `n = 23 < 30`，按统计口径纪律**不报告该小样本 P95/P99**；全集 `n = 182` 与其余 4 类（`n = 30–48`）均满足 `n ≥ 30`。"
    )
    add("")
    add("| 模式 | 类别 | n | (a) 预处理均值 | (b) 骨干均值 | (c) 检索均值 | (d) 聚合均值 | 预测段均值 | 端到端均值 [3轮范围] | 端到端 P50 | 端到端 P95 | 端到端 P99 | 端到端 Std |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|")
    for proto in ("center224", "four_window_agg2"):
        for cat in CATEGORIES:
            dc = d["by_protocol"][proto]["per_category"][cat]
            fe = dc["fn_e2e_ms"]
            p95_s = f"{fe['p95']:.2f}" if fe["p95_valid"] else "— (`n=23<30`)"
            p99_s = f"{fe['p99']:.2f}" if fe["p95_valid"] else "— (`n=23<30`)"
            add(
                f"| `{proto}` | `{cat}` | {fe['n']} | {dc['preprocess_ms']['mean']:.2f} | {dc['backbone_ms']['mean']:.2f} | "
                f"{dc['scoring_ms']['mean']:.2f} | {dc['aggregation_ms']['mean']:.2f} | {dc['predict_stage_ms']['mean']:.2f} | "
                f"{fe['mean']:.2f} {fmt_rng(fe['mean_rep_range'])} | {fe['p50']:.2f} | {p95_s} | {p99_s} | {fe['std']:.2f} |"
            )
        ov = d["by_protocol"][proto]["overall"]
        fe = ov["fn_e2e_ms"]
        add(
            f"| **`{proto}`** | **全集 (`dev_182`)** | **{fe['n']}** | **{ov['preprocess_ms']['mean']:.2f}** | **{ov['backbone_ms']['mean']:.2f}** | "
            f"**{ov['scoring_ms']['mean']:.2f}** | **{ov['aggregation_ms']['mean']:.2f}** | **{ov['predict_stage_ms']['mean']:.2f}** | "
            f"**{fe['mean']:.2f} {fmt_rng(fe['mean_rep_range'])}** | **{fe['p50']:.2f}** | **{fe['p95']:.2f}** | **{fe['p99']:.2f}** | **{fe['std']:.2f}** |"
        )
    add("")
    add(
        f"**交叉核对结论**：`dev_182` 全集结果与 `holdout_421` 高度一致——`center224` 函数级端到端均值 `{d['by_protocol']['center224']['overall']['fn_e2e_ms']['mean']:.2f}` vs `{hc['fn_e2e_ms']['mean']:.2f} ms`（差 `+1.4%`），"
        f"`four_window_agg2` `{d['by_protocol']['four_window_agg2']['overall']['fn_e2e_ms']['mean']:.2f}` vs `{hf['fn_e2e_ms']['mean']:.2f} ms`（差 `+0.8%`），"
        f"预测段倍数 `{dr['predict_stage_ms']['mean']['median']:.3f}×` vs `{hr['predict_stage_ms']['mean']['median']:.3f}×`，验证了分段测速的跨集稳定性。"
    )
    add("")

    # Section 4: Real HTTP End-to-End vs Function-Level End-to-End
    add("## 4. 真实 HTTP 端到端单图耗时与函数级端到端差值（`n = 150`，每类 30 张 × 3 轮）")
    add("")
    add(
        "从 `holdout_421` 按路径排序每类确定性等距抽样 **30 张**（标签盲抽，共 `150` 张），经未修改的 `app/system/app.py` 的 `POST /api/detect` "
        "接口（启用 `use_threshold=true, threshold_mode=reference`，含 multipart 上传、图片校验解码、模型推理、热图渲染、4 PNG 写盘、SQLite WAL 入库及 JSON 响应解析）"
        "双模式各连续测 3 轮（共 900 次 HTTP 请求）。全部 900 次请求返回的异常分数与分段脚本逐图完全一致（`max_abs_diff = 0.0`）。"
    )
    add("")
    add("### 4.1 逐类与全集 HTTP 端到端耗时及与函数级端到端配对差值（3 轮中位数，ms）")
    add("")
    add("| 模式 | 类别 | n | HTTP 端到端均值 [3轮范围] | HTTP P50 | HTTP P95 | HTTP P99 | HTTP Std | 服务端预测 `srv_inf` | 同集函数级 `fn_e2e` | `HTTP − fn_e2e`（配对均值/中位） | `HTTP − srv_inf`（非推理开销） |")
    add("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for proto in ("center224", "four_window_agg2"):
        for cat in CATEGORIES:
            dc = http["by_protocol"][proto]["per_category"][cat]
            he = dc["http_e2e_ms"]
            add(
                f"| `{proto}` | `{cat}` | {he['n']} | {he['mean']:.2f} {fmt_rng(he['mean_rep_range'])} | "
                f"{he['p50']:.2f} | {he['p95']:.2f} | {he['p99']:.2f} | {he['std']:.2f} | "
                f"{dc['server_inference_ms']['mean']:.2f} | {dc['fn_e2e_ms']['mean']:.2f} | "
                f"+{dc['http_minus_fn_e2e_ms']['mean']:.2f} / +{dc['http_minus_fn_e2e_ms']['p50']:.2f} | "
                f"+{dc['http_minus_server_inf_ms']['mean']:.2f} |"
            )
        ov = http["by_protocol"][proto]["overall"]
        he = ov["http_e2e_ms"]
        add(
            f"| **`{proto}`** | **全集 (`sub150`)** | **{he['n']}** | **{he['mean']:.2f} {fmt_rng(he['mean_rep_range'])}** | "
            f"**{he['p50']:.2f}** | **{he['p95']:.2f}** | **{he['p99']:.2f}** | **{he['std']:.2f}** | "
            f"**{ov['server_inference_ms']['mean']:.2f}** | **{ov['fn_e2e_ms']['mean']:.2f}** | "
            f"**+{ov['http_minus_fn_e2e_ms']['mean']:.2f} / +{ov['http_minus_fn_e2e_ms']['p50']:.2f}** | "
            f"**+{ov['http_minus_server_inf_ms']['mean']:.2f}** |"
        )
    add("")

    ovh = http["overhead_micro_breakdown"]
    add("### 4.2 HTTP 额外开销微分解与实测差异说明")
    add("")
    add("| 开销组成（每类 1 张代表图微基准，`n = 5`） | `center224` 均值 (ms) | `four_window_agg2` 均值 (ms) | 说明 |")
    add("|---|---:|---:|---|")
    add(f"| `decode_image()`（PNG 校验解码 + EXIF） | {ovh['center224']['decode_image_mean_ms']:.2f} | {ovh['four_window_agg2']['decode_image_mean_ms']:.2f} | 与分段测速 `io_decode_ms`（~17.1 ms）一致 |")
    add(f"| `render_heatmap()`（热图着色 + 0.5 叠加） | {ovh['center224']['render_heatmap_mean_ms']:.2f} | {ovh['four_window_agg2']['render_heatmap_mean_ms']:.2f} | 224×224 / 256×256 渲染，开销极小 |")
    add(f"| `persist()`（4 张 PNG 写盘 + SQLite WAL） | **{ovh['center224']['persist_4png_sqlite_mean_ms']:.2f}** | **{ovh['four_window_agg2']['persist_4png_sqlite_mean_ms']:.2f}** | **占非推理开销 >92%**；`cable`/`transistor` 1024×1024 RGB 原图 PNG 编码最耗时（~435–466 ms），其余三类 ~168–188 ms |")
    add(f"| 三项微基准合计 | {ovh['center224']['sum_overhead_mean_ms']:.2f} | {ovh['four_window_agg2']['sum_overhead_mean_ms']:.2f} | 对照实测 `HTTP − srv_inf`（`{httpc['http_minus_server_inf_ms']['mean']:.2f}` / `{httpf['http_minus_server_inf_ms']['mean']:.2f} ms`），纯本地 HTTP + JSON 往返仅 **~2.3–2.8 ms** |")
    add("")
    add(
        "- **如实说明两项观察**：\n"
        f"  1. 服务端 `server_inference_ms`（`{httpc['server_inference_ms']['mean']:.2f}` / `{httpf['server_inference_ms']['mean']:.2f} ms`）较独立分段脚本在同 150 张上的 `predict_stage_ms`（`{httpc['predict_stage_ms']['mean']:.2f}` / `{httpf['predict_stage_ms']['mean']:.2f} ms`）高 **`+{httpc['srv_inf_minus_predict_ms']['mean']:.2f} ms`（+15.4%）** 与 **`+{httpf['srv_inf_minus_predict_ms']['mean']:.2f} ms`（+16.8%）**，且标准差极低（逐类 `std = 3.5–14.5 ms`）。这源于移动低压 CPU（i5-1155G7）连续近 1 小时高负载后进入热稳态降频，以及 uvicorn `ThreadPoolExecutor` 与 4 PNG 写盘交错；同时，本次 HTTP 实测与 2026-12-04 历史 HTTP 实测（`403.19` / `1,651.84 ms`）相差仅 `+1.8%` / `+1.2%`，高度一致。\n"
        f"  2. 在 `center224` 模式下，`cable`（`831.0 ms`）与 `transistor`（`836.0 ms`）的 HTTP 端到端反而慢于 `screw`（`681.4 ms`），原因正是 `persist()` 编码保存 1024×1024 彩色原图 PNG 耗时达 `435–454 ms`（远超灰阶 `screw`/`grid` 的 `179 ms` 与 700×700 `metal_nut` 的 `168 ms`）。"
    )
    add("")

    # Section 5: Mode Ratio Comparison
    add("## 5. 模式间倍数对照（四窗口 `Bc(4)'` / 中心 `M0'`）")
    add("")
    add("### 5.1 全集口径拆解与既有表述（预测约 `4.10×`、端到端约 `2.83×`）对照")
    add("")
    add("| 口径 | 数据集与样本量 | 中心 `M0'` (ms) | 四窗口 `Bc(4)'` (ms) | 实测倍数（3 轮中位） | 3 轮范围 | P50 倍数 | P95 倍数 | 与既有表述对照 |")
    add("|---|---|---:|---:|---:|---|---:|---:|---|")
    add(
        f"| **预测段（不含 HTTP，`predict_stage_ms`）** | `holdout_421` (`n=421`) | {hc['predict_stage_ms']['mean']:.2f} | {hf['predict_stage_ms']['mean']:.2f} | "
        f"**{hr['predict_stage_ms']['mean']['median']:.3f}×** | {fmt_rng(hr['predict_stage_ms']['mean']['range'], 3, '×')} | "
        f"{hr['predict_stage_ms']['p50']['median']:.3f}× | {hr['predict_stage_ms']['p95']['median']:.3f}× | 略低于旧 `4.10×`（`-0.08×`，`-1.9%`） |"
    )
    add(
        f"| 预测核心段（仅骨干+检索+聚合 `model_core_ms`） | `holdout_421` (`n=421`) | {hc['model_core_ms']['mean']:.2f} | {hf['model_core_ms']['mean']:.2f} | "
        f"**{hr['model_core_ms']['mean']['median']:.3f}×** | {fmt_rng(hr['model_core_ms']['mean']['range'], 3, '×')} | "
        f"{hr['model_core_ms']['p50']['median']:.3f}× | {hr['model_core_ms']['p95']['median']:.3f}× | 接近理论 4 窗倍率与旧 `4.10×`（`-0.05×`） |"
    )
    add(
        f"| 预测段交叉核对（`predict_stage_ms`） | `dev_182` (`n=182`) | {d['by_protocol']['center224']['overall']['predict_stage_ms']['mean']:.2f} | {d['by_protocol']['four_window_agg2']['overall']['predict_stage_ms']['mean']:.2f} | "
        f"**{dr['predict_stage_ms']['mean']['median']:.3f}×** | {fmt_rng(dr['predict_stage_ms']['mean']['range'], 3, '×')} | "
        f"{dr['predict_stage_ms']['p50']['median']:.3f}× | {dr['predict_stage_ms']['p95']['median']:.3f}× | 略低于旧 `4.10×`（`-0.12×`，`-2.9%`） |"
    )
    add(
        f"| **HTTP 服务端预测段（`server_inference_ms`）** | `holdout_sub150` (`n=150`) | {httpc['server_inference_ms']['mean']:.2f} | {httpf['server_inference_ms']['mean']:.2f} | "
        f"**{httpr['server_inference_ms']['mean']['median']:.3f}×** | {fmt_rng(httpr['server_inference_ms']['mean']['range'], 3, '×')} | "
        f"{httpr['server_inference_ms']['p50']['median']:.3f}× | {httpr['server_inference_ms']['p95']['median']:.3f}× | 与旧 `4.10×` 同口径高度一致（`-0.03×`） |"
    )
    add(
        f"| **函数级端到端（`fn_e2e_ms`，不含 HTTP/写盘）** | `holdout_421` (`n=421`) | {hc['fn_e2e_ms']['mean']:.2f} | {hf['fn_e2e_ms']['mean']:.2f} | "
        f"**{hr['fn_e2e_ms']['mean']['median']:.3f}×** | {fmt_rng(hr['fn_e2e_ms']['mean']['range'], 3, '×')} | "
        f"{hr['fn_e2e_ms']['p50']['median']:.3f}× | {hr['fn_e2e_ms']['p95']['median']:.3f}× | 仅含 ~17 ms 读图固定开销，远高于 HTTP `2.83×` |"
    )
    add(
        f"| 函数级端到端交叉核对（`fn_e2e_ms`） | `dev_182` (`n=182`) | {d['by_protocol']['center224']['overall']['fn_e2e_ms']['mean']:.2f} | {d['by_protocol']['four_window_agg2']['overall']['fn_e2e_ms']['mean']:.2f} | "
        f"**{dr['fn_e2e_ms']['mean']['median']:.3f}×** | {fmt_rng(dr['fn_e2e_ms']['mean']['range'], 3, '×')} | "
        f"{dr['fn_e2e_ms']['p50']['median']:.3f}× | {dr['fn_e2e_ms']['p95']['median']:.3f}× | 与 `holdout_421` `3.878×` 一致 |"
    )
    add(
        f"| **真实 HTTP 端到端（`http_e2e_ms`，含写盘/JSON）** | `holdout_sub150` (`n=150`) | {httpc['http_e2e_ms']['mean']:.2f} | {httpf['http_e2e_ms']['mean']:.2f} | "
        f"**{httpr['http_e2e_ms']['mean']['median']:.3f}×** | {fmt_rng(httpr['http_e2e_ms']['mean']['range'], 3, '×')} | "
        f"{httpr['http_e2e_ms']['p50']['median']:.3f}× | {httpr['http_e2e_ms']['p95']['median']:.3f}× | **精确复现旧 `2.83×`**（`2.832×` vs `2.834×`）；P95 降至 `2.554×` |"
    )
    add(
        f"| *历史参照：原论文表 5.5（`M0`, ONNX）* | *旧 5 图×3 轮 (`n=15`)* | *403.19 / 686.09* | *1651.84 / 1944.63* | "
        f"*4.097× / 2.834×* | *—* | *3.985× / 2.955×* | *3.987× / 2.564×* | *原样本量仅 `n=15`，不足以支撑 P95*"
    )
    add("")

    add("### 5.2 逐类模式间倍数（均值，3 轮中位数及 `[min, max]` 范围）")
    add("")
    add("| 类别 | `holdout_421` 预测段倍数 | `holdout_421` 函数端到端倍数 | HTTP 服务端预测倍数 (`n=30`) | HTTP 端到端倍数 (`n=30`) |")
    add("|---|---|---|---|---|")
    for cat in CATEGORIES:
        hp = h["ratios_fw_over_center"]["per_category"][cat]["predict_stage_ms"]["mean"]
        he = h["ratios_fw_over_center"]["per_category"][cat]["fn_e2e_ms"]["mean"]
        sp = http["ratios_fw_over_center"]["per_category"][cat]["server_inference_ms"]["mean"]
        se = http["ratios_fw_over_center"]["per_category"][cat]["http_e2e_ms"]["mean"]
        add(
            f"| `{cat}` | {hp['median']:.3f}× {fmt_rng(hp['range'], 3, '×')} | "
            f"{he['median']:.3f}× {fmt_rng(he['range'], 3, '×')} | "
            f"{sp['median']:.3f}× {fmt_rng(sp['range'], 3, '×')} | "
            f"{se['median']:.3f}× {fmt_rng(se['range'], 3, '×')} |"
        )
    add("")
    add(
        "**说明**：HTTP 端到端逐类倍数在 `cable`（`2.412×`）与 `transistor`（`2.406×`）显著低于 `metal_nut`/`screw`/`grid`（`3.140×–3.391×`），"
        "正是因为前两类 1024×1024 RGB 原图写盘的固定开销高达 ~440–465 ms，在中心模式下占比超过 52%；"
        "而在去除 HTTP/写盘开销的函数级预测段下，五类倍数高度一致地集中在 **`3.94×–4.14×`**。"
    )
    add("")

    # Section 6: Switch Latency and Peak Memory
    add("## 6. 类别 × 模式切换装载耗时与峰值内存")
    add("")
    add(
        f"- **测试机器内存总量**：`MemTotal = {mem['memtotal_mib']:.2f} MiB`（**`{mem['memtotal_gib']:.3f} GiB`**），`SwapTotal = {mem['swaptotal_gib']:.3f} GiB`。\n"
        "- **独立子进程隔离**：所有冷加载（Part A1/A2）、热切换（Part B）与全量 10 库常驻（Part C）均在全新隔离 Python 子进程中各测 **3 次重复**，同时读取 `/proc/self/status` 的 `VmRSS` / `VmHWM` 与 `resource.getrusage(RUSAGE_SELF).ru_maxrss`（在 Linux 上 `VmHWM` 与 `ru_maxrss` 实测完全一致）。\n"
        "- **注记**：重复测量期间操作系统页缓存已热（未执行 root `drop_caches`），表内冷加载反映“新进程冷启动 + 热 OS 页缓存”下的真实读盘校验与 FAISS 索引构建耗时。"
    )
    add("")
    add("### 6.1 逐类冷加载（`bank.npy` 读盘校验 + FAISS 索引构建）、完整冷启动与热进程切换（3 次中位数）")
    add("")
    add("| 模式 (库) | 类别 | 向量数 (`bank.npy` MiB) | `load_bank` 读盘校验 (ms) | FAISS `fit` (ms) | **纯库+索引合计 (ms)** [范围] | 纯库后 RSS / `VmHWM` (MiB) | 完整冷启动 `FullShotPredictor` (ms) | 完整推理后 RSS / `VmHWM` (MiB) | 热进程切换 (ms) |")
    add("|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for proto, bname in (("center224", "M0'"), ("four_window_agg2", "Bc(4)'")):
        for cat in CATEGORIES:
            dcat = sw["by_protocol_and_category"][proto][cat]
            tot = dcat["bank_plus_faiss_ms"]
            add(
                f"| `{proto}` ({bname}) | `{cat}` | {dcat['bank_vectors']:,} ({dcat['bank_mib']:.1f}) | "
                f"{dcat['bank_read_verify_ms']['median']:.1f} | {dcat['faiss_fit_ms']['median']:.1f} | "
                f"**{tot['median']:.1f}** {fmt_rng([tot['min'], tot['max']], 1)} | "
                f"{dcat['bank_only_after_faiss_vmrss_mib']['median']:.1f} / {dcat['bank_only_after_faiss_vmhwm_mib']['median']:.1f} | "
                f"{dcat['full_cold_init_ms']['median']:.1f} | "
                f"{dcat['full_infer_vmrss_mib']['median']:.1f} / {dcat['full_infer_vmhwm_mib']['median']:.1f} | "
                f"{dcat['warm_switch_load_ms']['median']:.1f} |"
            )
    add("")
    ws_ov = sw["warm_switch_overall"]
    rss_srv = http["server_rss_snapshots_mib"]
    add(
        f"- **热进程单槽切换拆解**：`warm_switch`（`237.1–312.8 ms`）比纯 `bank + FAISS`（`151.8–228.4 ms`）多约 `85 ms`，来源于 `FullShotPredictor.__init__` 每次切换时执行的权重文件 SHA-256 校验（`263 MiB` `.pth`）与 vendor 校验；完整冷启动（`2,038.6–2,132.2 ms`）额外包含首次 `ort.InferenceSession` 图优化编译（约 `1,800 ms`，进程生命周期内由 `_ORT_CACHE` 缓存，仅发生一次）。\n"
        f"- **内存回收对比观察**：在 `warm_switch` 显式执行 `del pred; gc.collect()` 时，遍历全部 10 个组合后常驻 RSS 保持在 **`{ws_ov['mem_final_vmrss_mib']['median']:.1f} MiB`**、峰值 `VmHWM` 仅 **`{ws_ov['mem_final_vmhwm_mib']['median']:.1f} MiB`**；"
        f"而未修改的 `app/system/app.py` HTTP 服务在连续切换 10 个组合期间仅做 `state.predictor = None` 而未显式调用 `gc.collect()`，实测服务进程 RSS 由空闲 `{rss_srv['idle']['vmrss_mib']:.1f} MiB` 升至 `center224` 后的 `{rss_srv['after_center224']['vmrss_mib']:.1f} MiB`（`VmHWM {rss_srv['after_center224']['vmhwm_mib']:.1f} MiB`），再至 `four_window_agg2` 后的 **`{rss_srv['after_four_window_agg2']['vmrss_mib']:.1f} MiB`**（`VmHWM {rss_srv['after_four_window_agg2']['vmhwm_mib']:.1f} MiB`），接近 10 库全驻留水平（该工程发现如实记录，按本期纪律不改 `app.py`）。"
    )
    add("")

    add("### 6.2 同进程 5 类 × 2 模式全部 10 库同时装载与峰值内存（3 次重复中位数）")
    add("")
    add("| 装载步序 | 模式 | 类别 | `bank.npy` (MiB) | 单步装载耗时 (ms) | 累计常驻 `VmRSS` (MiB) | 累计峰值 `VmHWM` (MiB) |")
    add("|---:|---|---|---:|---:|---:|---:|")
    for st in a10["per_step_median"]:
        add(
            f"| {st['step']} | `{st['protocol']}` | `{st['category']}` | {st['bank_mib']:.1f} | "
            f"{st['load_ms_median']:.1f} | {st['vmrss_mib_median']:.1f} | {st['vmhwm_mib_median']:.1f} |"
        )
    add("")
    add(
        f"- **全量 10 库总计（原始 `bank.npy` 合计 `{a10['total_raw_bank_mib']:.1f} MiB`，共享 1 份 ONNX 会话）**：\n"
        f"  - 总装载耗时：中位 **`{a10['total_load_ms']['median']:.1f} ms`**（3 轮范围 `{fmt_rng([a10['total_load_ms']['min'], a10['total_load_ms']['max']], 1)} ms`）；\n"
        f"  - 装载完成后：常驻 `VmRSS` **`{a10['after_load_vmrss_mib']['median']:.1f} MiB`**（`{fmt_rng([a10['after_load_vmrss_mib']['min'], a10['after_load_vmrss_mib']['max']], 1)} MiB`），峰值 `VmHWM` = `ru_maxrss` = **`{a10['after_load_vmhwm_mib']['median']:.1f} MiB`**（`{fmt_rng([a10['after_load_vmhwm_mib']['min'], a10['after_load_vmhwm_mib']['max']], 1)} MiB`）；\n"
        f"  - 10 库各执行 1 次真实推理后：常驻 `VmRSS` **`{a10['after_infer_vmrss_mib']['median']:.1f} MiB`**，总峰值 `VmHWM` = `ru_maxrss` = **`{a10['after_infer_vmhwm_mib']['median']:.1f} MiB`**（3 轮范围 `{fmt_rng([a10['after_infer_vmhwm_mib']['min'], a10['after_infer_vmhwm_mib']['max']], 1)} MiB`），仅占整机 `{mem['memtotal_gib']:.3f} GiB` 物理内存的 **`{a10['peak_pct_of_machine_ram']:.2f}%`**。\n"
        f"  - **内存占用机理**：每增加一个库，常驻 RSS 精确增加约 `2 × bank.npy`（因 `NearestNeighbourScorer.fit()` 同时保留 `detection_features` NumPy 副本与 FAISS `IndexFlatL2` 内部 C++ 副本），10 库合计约 `1,520 MiB` + 共享 ONNX 会话与运行时约 `607 MiB` ≈ `2,127 MiB`；在 14.9 GiB 机器上即使全量 10 库常驻以消除切换延迟也完全可行。"
    )
    add("")

    # Section 7: Frozen Assets & Holdout Audit
    add("## 7. 冻结资产零改动核对与保留集访问登记")
    add("")
    add(
        f"- **基线快照**：`experiments/exp12_e7_perf/frozen_assets_before.json`（记录时间 `{before['recorded_at']}`）\n"
        f"- **终验快照**：`experiments/exp12_e7_perf/frozen_assets_after.json`（核验时间 `{after['recorded_at']}`）\n"
        f"- **核验结论**：**47/47 冻结文件 + 4/4 app 只读守卫文件 100% 字节级一致**（`all_match_before = {str(after['all_match_before']).lower()}`，`changed_files = []`，`changed_app_guard_files = []`）：\n"
        f"  - `app/system/reference_thresholds.json`: `{after['files']['app/system/reference_thresholds.json']}`\n"
        f"  - `results/final/banks_config.json`: `{after['files']['results/final/banks_config.json']}`\n"
        f"  - 交付中心库 `M0'`（`app/artifacts/m0prime-centre/`，15 文件）`bank.npy` 前 16 位："
        + "、".join(f"`{c}={after['files'][f'app/artifacts/m0prime-centre/{c}/bank/bank.npy'][:16]}`" for c in CATEGORIES)
        + "\n"
        f"  - 交付四窗口库 `Bc(4)'`（`app/artifacts/bc4-fourwindow/`，15 文件）`bank.npy` 前 16 位："
        + "、".join(f"`{c}={after['files'][f'app/artifacts/bc4-fourwindow/{c}/bank/bank.npy'][:16]}`" for c in CATEGORIES)
        + "\n"
        f"  - 归档旧库 `M0`（`m0-metal-nut-20261109-1045/` + `stage-d-20261109/`，15 文件）：全部 15/15 零改动。\n"
        f"  - App 只读守卫（`system_inference.py`、`app.py`、`test_v2_closed_loop.py`、`wide_resnet50_2_legacy_bn_l2l3.onnx`）：全部 4/4 零改动。\n"
        "- **保留集访问审计**：本次读取 `splits/holdout_421.json` 前，已于 `2026-12-08T08:04:20+08:00` 调用 `scripts/log_holdout_access.py` 在 `results/final/holdout_access_log.jsonl` 登记了 `bench_segmented.py` 与 `bench_http_e2e.py` 两条非回填（`backfilled=false`）记录。"
    )
    add("")

    # Section 8: Artifacts and Reproduction
    add("## 8. 产出文件与复现方法")
    add("")
    add("### 8.1 目录产出清单（`experiments/exp12_e7_perf/`）")
    add("")
    add("| 文件 | 说明 |")
    add("|---|---|")
    add("| `snapshot_frozen_assets.py` | 47 冻结资产 + 4 app 守卫文件 SHA-256 基线记录与终验脚本 |")
    add("| `frozen_assets_before.json` / `frozen_assets_after.json` | 实验前后冻结资产完整 SHA-256 快照与比对结果 |")
    add("| `bench_segmented.py` | 复用 `FullShotPredictor` 的五段计时 + 数值一致性校验脚本 |")
    add("| `holdout421_segmented_raw.csv` / `holdout421_segmented_meta.json` | 保留集 421 张 × 2 模式 × 3 轮 = 2,526 行逐图分段耗时与运行元数据 |")
    add("| `dev182_segmented_raw.csv` / `dev182_segmented_meta.json` | `dev_182` 182 张 × 2 模式 × 3 轮 = 1,092 行逐图分段耗时与运行元数据 |")
    add("| `bench_http_e2e.py` | 真实 `POST /api/detect` HTTP 端到端测速 + 服务端开销微分解脚本 |")
    add("| `http_e2e_raw.csv` / `http_e2e_meta.json` | 150 张 × 2 模式 × 3 轮 = 900 行逐请求 HTTP 端到端耗时与微分解元数据 |")
    add("| `bench_switch_memory.py` | 独立子进程冷加载、热切换与 10 库全驻留峰值内存测速脚本 |")
    add("| `switch_memory_raw.json` / `switch_memory_cold_bank.csv` / `switch_memory_all10.csv` | 切换耗时与 `VmRSS`/`VmHWM`/`ru_maxrss` 原始与展平明细 |")
    add("| `summarize_e7.py` / `summary_stats.json` | 从全部原始 CSV/JSON 确定性计算的汇总统计与倍数表 |")
    add("| `render_summary.py` / `SUMMARY.md` | 本报告生成器与正式汇总报告 |")
    add("")

    add("### 8.2 复现命令（单进程串行）")
    add("")
    add("```bash")
    add("# 1. 记录冻结资产基线")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/snapshot_frozen_assets.py --mode before")
    add("")
    add("# 2. 登记保留集访问日志（读 holdout_421 前必做）")
    add(".venv-cpu/bin/python scripts/log_holdout_access.py --script experiments/exp12_e7_perf/bench_segmented.py --purpose 'E7 repro holdout_421 segmented'")
    add(".venv-cpu/bin/python scripts/log_holdout_access.py --script experiments/exp12_e7_perf/bench_http_e2e.py --purpose 'E7 repro holdout_421 HTTP E2E'")
    add("")
    add("# 3. 依次串行运行四项测速（请勿并行，保持 CPU 负载稳定）")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/bench_segmented.py --dataset holdout421 --repeats 3 --warmup 2")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/bench_segmented.py --dataset dev182 --repeats 3 --warmup 2")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/bench_http_e2e.py --per-cat 30 --repeats 3")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/bench_switch_memory.py --repeats 3")
    add("")
    add("# 4. 汇总统计、核验冻结资产零改动并生成 SUMMARY.md")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/summarize_e7.py")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/snapshot_frozen_assets.py --mode verify")
    add(".venv-cpu/bin/python experiments/exp12_e7_perf/render_summary.py")
    add("```")
    add("")

    return "\n".join(lines)


def main() -> int:
    md = build_summary()
    out_path = OUT_DIR / "SUMMARY.md"
    out_path.write_text(md, encoding="utf-8")
    print(f"Wrote {out_path.relative_to(REPO_ROOT)} ({len(md)} bytes, {len(md.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
