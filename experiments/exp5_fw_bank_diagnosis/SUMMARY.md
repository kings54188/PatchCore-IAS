# Exp5 Phase 0 诊断汇总：在线四窗口 + M0 共享库性能退化机理、开发集对照与 Bc(4) 建库路径摸底

- **执行时间**：2026-12-07 13:53–14:10 (+08:00)，总耗时 `1016.98 s`（约 17.0 分钟）
- **运行环境**：`11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz`、14 GiB RAM、`.venv-cpu`、`onnx` 后端（冻结 Legacy-BN ONNX 模型 `app/system/models/wide_resnet50_2_legacy_bn_l2l3.onnx`）
- **只读与一致性校验（VERIFIED）**：
  - 全部 5 类归档 M0 特征库运行前后 SHA-256 零变动（`m0_banks_unchanged = true`）；未修改 `app/` 源码、未修改论文、未提交 git。
  - 保留集 421 张逐张 `agg2_score` 与 `experiments/exp4_online_fourwindow_holdout/per_image_scores.csv` 核对：`compared_images = 421`，`max_abs_diff = 0.0`（bit-exact 复现）。
  - 开发集 182 张 5 类 `Normal Max` 与 `app/system/reference_thresholds.json` 中 `four_window_agg2.t_max` 逐类核对：最大差异 `2.10e-7`（float32 精度一致）。

---

## 一、任务一：病因确认（保留集 421 张最大响应落点分析）

使用与 exp4 完全一致的在线四窗口管线（`FullShotPredictor.predict_four_window`，256×256 融合异常图、共享 M0 中心裁剪库 + Agg-2 `K=256`），对 `splits/holdout_421.json` 全部 421 张图（正常 142 / 异常 279）记录融合异常图最大值落点 `(argmax_y, argmax_x)`，判定是否落在中心区 `[16:240)×[16:240)` 之外的**边带**（`y < 16 or y >= 240 or x < 16 or x >= 240`）。逐图明细见 `argmax_locations.csv`，汇总统计见 `argmax_summary.json`。

### 1.1 逐类正常图 vs 异常图边带落点统计（VERIFIED）

| 类别 | 正常图总数 | 正常图边带落点数 | **正常图边带落点率** | 正常图 Top-256 平均边带占比 | 异常图总数 | 异常图边带落点数 | **异常图边带落点率** | 异常图 Top-256 平均边带占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `metal_nut` | 15 | 4 | **26.7%** | 23.0% | 64 | 1 | 1.6% | 1.0% |
| `screw` | 29 | 12 | **41.4%** | 30.4% | 83 | 12 | 14.5% | 11.2% |
| `cable` | 41 | 38 | **92.7%** | 76.5% | 64 | 3 | 4.7% | 3.8% |
| `transistor` | 42 | 41 | **97.6%** | 94.8% | 28 | 4 | 14.3% | 10.7% |
| `grid` | 15 | 14 | **93.3%** | 86.3% | 40 | 0 | 0.0% | 2.4% |
| **宏平均 (5 类)** | — | — | **70.34%** | **62.20%** | — | — | **7.00%** | **5.84%** |
| **微平均 (总计)** | 142 | 109 | **76.76%** | **67.89%** | 279 | 20 | **7.17%** | **5.87%** |

> 补充对照：开发集 182 张同口径实测呈现高度一致规律——宏平均正常图边带落点率 **71.22%**（微平均 `47/60 = 78.33%`），异常图仅 **7.65%**（微平均 `11/122 = 9.02%`）；其中 `screw` 开发集正常图边带落点率为 `7/12 (58.3%)`。

### 1.2 核心机理实证：重点剖析 `screw` 29 张正常图

虽然 `screw` 正常图的整体边带落点率为 `12/29 (41.4%)`，表面上低于 `cable/transistor/grid`（92.7%–97.6%），但按分数排序后呈现**决定性的双峰分层**：

1. **高分正常假阳性 100% 由边带主导**：
   - 29 张正常图中，**得分最高的前 11 张（11/11 = 100%）最大响应全部落在边带**（`agg2_score` 高达 `2.2115–3.3691`，全线覆盖甚至远超 `screw` 异常图中位数 `2.2603` 与最小值 `1.3107`）。
   - 落点坐标高度集中在四向边缘中点附近：`y ∈ {12, 13}` 或 `y ∈ {241, 243}`（`x ≈ 120–138`），以及 `x ∈ {13, 14}` 或 `x ∈ {241, 244}`（`y ≈ 125–134`）——对应细长螺丝呈竖直或水平旋转时，螺帽/螺尖恰好伸入 256×256 外圈 `[0:16)` / `[240:256)` 边带的几何场景。
   - **边带组（12 张）正常图均值 `agg2 = 2.763`（最高 `3.369`）**，而**中心区组（17 张）正常图均值仅 `1.563`（最高 `2.023`）**，二者相差 **+1.200**。
2. **次级效应（四窗口平移边界与高斯外溢）解释为何仅裁回中心区仍不能彻底恢复**：
   - 在中心区组 17 张中，第 12–25 名（`agg2 = 1.42–2.02`）的极大值几乎全部贴在 `y ∈ {32, 223}` 或 `x ∈ {32, 223}` 的四窗口重叠权重跳变边界线上。
   - 我们在同一张 256×256 融合图上做了反事实测试（`center_only_agg2`，仅在 `[16:240)×[16:240)` 内取 Top-256 均值）：
     - `cable` / `transistor` / `grid` 的保留集 AUROC 立刻恢复至 `0.9981 / 0.9966 / 0.9983`（`Normal Max` 分别下降 `0.53 / 0.49 / 0.05`）；
     - `screw` 的保留集 AUROC 仅从 `0.6477` 回升至 `0.6963`（对比标准中心裁剪 M0 为 `0.9821`，离线四窗口汇池库 Bc(4)+Agg-2 为 `0.9755`）。
   - 这证明病因由两层同源机理构成：**直接主因**是 M0 特征库只覆盖中心 224 区域，四窗口查询到的边带正常纹理（特别是伸入边带的螺丝端部、电缆/晶体管/网格外圈）在库中缺失导致正常高响应；**叠加因素**是四窗口相对中心裁剪存在 `±16 px` 位移、224×224 tile 边缘卷积零填充上下文变化及 `sigma=4` 高斯平滑外溢，导致即便去掉外圈 16 px，M0 单中心库仍无法匹配四窗口特征分布。因此**必须以四窗口汇池建库 Bc(4) 解决分布失配**，而不能靠简单裁边绕过。

---

## 二、任务二：开发集对照（`dev_182`，在线四窗口 + M0 + Agg-2）

- **清单校验（VERIFIED）**：定位到 `splits/dev_182.json`，核对总样本 **182 张**（正常 **60** / 异常 **122**；`metal_nut` 7/29、`screw` 12/36、`cable` 17/28、`transistor` 18/12、`grid` 6/17），与 `splits/manifest_summary.json` 完全一致。
- **产出文件**：`dev_per_image_scores.csv`（182 行明细）、`dev_results.json`（与 exp4 同口径指标与诊断）。

### 2.1 开发集 182 张逐类与宏平均四项指标（VERIFIED）

| 类别 | 正常/异常 | Image AUROC | FPR@TPR=1.0 (FP/N) | Margin (`min_anom − norm_max`) | Normal Max | 备注（exp4 保留集 421 同管线） |
|---|---:|---:|---:|---:|---:|---|
| `metal_nut` | 7 / 29 | `0.9310` | `0.5714` (4/7) | `-0.4837` | `3.8212` | Holdout AUROC `0.9990`, FPR@1 `0.0667` |
| `screw` | 12 / 36 | `0.7106` | `0.8333` (10/12) | `-1.4064` | `2.7948` | Holdout AUROC `0.6477`, FPR@1 `0.8621` |
| `cable` | 17 / 28 | `0.9958` | `0.0588` (1/17) | `-0.1561` | `3.9581` | Holdout AUROC `0.9840`, FPR@1 `0.2195` |
| `transistor` | 18 / 12 | `1.0000` | `0.0000` (0/18) | `+0.3032` | `3.1670` | Holdout AUROC `0.9821`, FPR@1 `0.2143` |
| `grid` | 6 / 17 | `1.0000` | `0.0000` (0/6) | `+0.0261` | `1.3942` | Holdout AUROC `0.9933`, FPR@1 `0.1333` |
| **宏平均 (Dev 182)** | **60 / 122** | **`0.9275`** | **`0.2927`** | **`-0.3434`** | **`3.0271`** | **Holdout 宏平均：`0.9212 / 0.2992 / -0.6576 / 3.3485`** |

### 2.2 跨配置与跨划分横向对照（VERIFIED）

| 方案与记忆库 | 数据集 | 宏平均 Image AUROC | 宏平均 FPR@TPR=1.0 | 宏平均 Margin | 宏平均 Normal Max | 来源 |
|---|---|---:|---:|---:|---:|---|
| **在线四窗口 + M0 库 + Agg-2** | **Dev 182** | **`0.9275`** | **`0.2927`** | **`-0.3434`** | **`3.0271`** | **本诊断实测** |
| **在线四窗口 + M0 库 + Agg-2** | **Holdout 421** | **`0.9212`** | **`0.2992`** | **`-0.6576`** | **`3.3485`** | exp4 实测（本诊断复现 diff=0） |
| 离线方案 C（Bc(4) 库 + Agg-2 K=256） | Dev 182 | `0.9912` | `0.0833` | `+0.2082` | `2.3762` | `v2-3090` `exp4_armc_agg_ablation.json` |
| 离线方案 C（Bc(4) 库 + Agg-2 K=256） | Holdout 421 | `0.9936` | `0.0760` | `-0.1257` | `2.6755` | `v2-3090` `exp4_armc_agg_ablation.json` |
| 标准中心裁剪（M0 库） | Holdout 421 | `0.9938` | `0.0665` | `-0.1898` | `3.0802` | exp4 实测 |

**结论**：在线四窗口 + M0 共享库在**开发集 182 张上同样出现系统性退化**（宏平均 AUROC `0.9275`、`screw` 仅 `0.7106`、`metal_nut` 亦跌至 `0.9310`），与保留集 `0.9212` 高度一致；而换用等容量四窗口汇池库 Bc(4) 后，dev 与 holdout 宏平均 AUROC 分别达 `0.9912` 与 `0.9936`，`Normal Max` 下降约 `0.65–0.67`，`FPR@TPR=1.0` 下降超过 `21` 个百分点。

---

## 三、任务三：Bc(4) 建库路径摸底（只读调查）

### 3.1 离线方案 C（Bc(4)）建库脚本、汇池与预处理口径（VERIFIED）

1. **脚本与产物定位**：
   - 共用建库原语：`experiments/E1_1_fov_pilot/scripts/e1_1_common.py`（`arm_c_tiles`、`compute_exact_percentage`、`build_legacy_patchcore`、`fit_bank_exact`）与 `experiments/final_gpu_batch/final_batch_common.py`（`get_or_build_arm_c_pool`、`sample_coreset_with_rng_offset`、`TARGET_BANK_SIZE`）。
   - 历史各批次等容量建库脚本：`grid/cable` 见 `experiments/E1_1_fov_pilot/scripts/e1_1_cloud_run.py`；`screw` 见 `experiments/E1_2_screw_followup/scripts/e1_2_cloud_run.py`；`metal_nut/transistor` 见 `experiments/E3X_fiveclass_scope_check/scripts/e3x_fiveclass_ac.py`；五类统一同卡复建计时见 `experiments/v2-3090-suite-conclusions/scripts/run_3090_suite.py`（`cmd_exp2`，结果记录在 `exp2_cost_3090.json`）。
   - 隔离推理适配器：`experiments/final_gpu_batch/arm_c_isolated_adapter.py` 与 `stage6_arm_c_e2e_verify.py`。（注：`stage4_c_ratio_10pct.py` 是 10% 固定比例即 4×M0 容量的敏感性变体，并非等容量 Bc(4)。）
2. **汇池方式、Coreset 比例与最终向量数（与 M0 精确等容量）**：
   - 每张正常训练图（`datasets-mvtec/<cat>/train/good/*.png`，5 类 1,241 张均完整在本地）先转 RGB、双线性缩放到 `256×256`（`Image.Resampling.BILINEAR`），裁切 4 个重叠 `224×224` 窗口 `TILES_C = ((0,0), (32,0), (0,32), (32,32))`，每窗口输出 `28×28 = 784` 个 `1024` 维向量，汇池为 `(N_train × 4 × 784, 1024)` 的 `float32` 候选池。
   - 使用 `ApproximateGreedyCoresetSampler`（随机投影至 `128` 维、起始点数 `10`、`seed=0`、`use_backbone_rng_offset=True`），比例按 `pct = (target_vectors + 0.5) / N_cand`（约 **2.500%**）抽取与 M0 完全等容量的向量数：

| 类别 | 正常训练图 | 候选 Patch 总数 (`×4×784`) | 候选池内存 (FP32) | 精确 Coreset 比例 | 最终向量数（= M0） | 导出 `bank.npy` 体积 |
|---|---:|---:|---:|---:|---:|---:|
| `metal_nut` | 220 | 689,920 | 2.83 GB | `0.02500072` | **17,248** | 70.65 MB |
| `screw` | 320 | 1,003,520 | 4.11 GB | `0.02500050` | **25,088** | 102.76 MB |
| `cable` | 224 | 702,464 | 2.88 GB | `0.02499986` | **17,561** | 71.93 MB |
| `transistor` | 213 | 667,968 | 2.74 GB | `0.02500045` | **16,699** | 68.40 MB |
| `grid` | 264 | 827,904 | 3.39 GB | `0.02499988` | **20,697** | 84.78 MB |
| **合计** | **1,241** | **3,891,776** | 峰值 4.11 GB | **≈ 2.500%** | **97,293** | **398.52 MB** |

3. **骨干与预处理口径**：
   - 骨干：`wide_resnet50_2`，冻结权重 `app/weights/wide_resnet50_2-95faca4d.pth`（SHA-256 `95faca4d...0950b8`），抽取 `['layer2', 'layer3']`，`patchsize=3`，`pretrain_embed_dimension=1024`，`target_embed_dimension=1024`。
   - **Legacy-BN 口径**：历史构建均采用 V1 Legacy-BN（`backbone` 在 `.train()` 态下经 `PatchCore.load()` 单次形状探测扰动 43 个 BN 层 / 129 个 buffer，随后切 `.eval()` 并验证 0 漂移）。`app/system/models/wide_resnet50_2_legacy_bn_l2l3.onnx` 已固化该 Legacy-BN 状态，可直接用于 CPU 快速特征提取。
   - 预处理：`PREPROCESS` = RGB、`uint8 / 255.0`、ImageNet 均值 `[0.485, 0.456, 0.406]` / 标准差 `[0.229, 0.224, 0.225]`。
   - 浮点口径提示：历史 3090 归档库在 `matmul.allow_tf32=False, cudnn.allow_tf32=True`（archive 模式）下生成；若在本地 CPU 重建，则为纯 FP32（无 TF32），生成库 SHA-256 会与 3090 归档不同，但预期指标分布高度一致（需经 dev_182 / holdout_421 复核）。

### 3.2 全盘搜索现存 Bc(4) 特征库结果（VERIFIED）

- **结论：本仓库中不存在现成的全量正式 Bc(4) 特征库，需要重新建库（或从外部 3090 原始归档包找回）。**
- 全盘检索 `.npy` / `.npz` / `bank.json` 及全部 `.zip`/`.tar` 归档后的盘点结果：
  1. 仓库内现存全量正式特征库仅有 5 类 **M0 中心裁剪库**（位于 `app/artifacts/m0-metal-nut-20261109-1045/` 与 `app/artifacts/stage-d-20261109/returned/results/`，及 `experiments/archive/exeriment1/repro/artifacts/` 下的同源副本）。
  2. 仓库内唯一以 `arm_C_bank.npy` 命名的 5 个文件位于 `experiments/archive/exeriment2/v2-3090-suite-20261128/results_v2_bundle/dryrun/exp2_banks_tmp/{cable,grid,metal_nut,screw,transistor}_arm_C_bank.npy`，经 `np.load` 实测全部为 `shape=(627, 1024), dtype=float32`（每个 2.57 MB）——这是 dry-run 每类仅抽 2 张训练图（`2 × 4 × 784 × 0.1 = 627`）生成的调试临时文件，**不可用于正式系统**。
  3. `v2-3090-suite` 曾使用的归档库 `bundle/assets/arm_c_seed0/<cat>/bank/bank.npy` 与 `exp2_cost_3090.json` 中的 3090 临时库均未随结论目录拷入本仓库。

### 3.3 对照 `app/artifacts` 导出为 app 可加载格式所需步骤（VERIFIED）

对照 `app/src/adrepro/m0_bank.py`（`save_bank` / `load_bank`）与 `app/src/adrepro/system_inference.py`（`FullShotPredictor.__init__`）：

1. **M0 `bank.json` 字段规范**：
   - 目录 `<group>/bank/` 必须是非 symlink 目录且**恰好只包含** `bank.npy` 与 `bank.json` 两个文件。
   - `bank.npy` 为 C-contiguous、有限值、2D `float32`、shape `[M, 1024]`。
   - `bank.json` 含 7 个顶层字段：`schema`（`"m0-bank-v1"`）、`dtype`（`"float32"`）、`shape`（`[M, 1024]`）、`bank_file_sha256`、`bank_raw_sha256`、`identity`（须与同级 `run_identity.json` 完全一致）、`statistics`（M0 记录 `build_seconds`, `candidate_patches`, `coreset_vectors`, `dimension`, `per_image_patch_grid`, `torch_peak_allocated_bytes`, `torch_peak_reserved_bytes`, `train_images`）。
2. **接入 app 所需步骤（不破坏冻结 M0 资产）**：
   - **步骤 1（建库并原子落盘）**：对 5 类正常训练图（1,241 张）按 Bc(4) 口径建库，使用 `adrepro.m0_bank.save_bank()` 原子写入独立目录（如 `app/artifacts/bc4-fourwindow/<cat>/bank/{bank.npy, bank.json}`）并配套写入 `run_identity.json`（显式声明 `bank_type="bc4_four_window"`, `tiles=TILES_C`, `coreset_ratio≈0.025`, `target_vectors`, `bn_mode="v1_legacy_43_129_0"`, `seed=0`, `weights_sha256`, `manifest_sha256`, `patchcore_commit`），**绝不覆盖或伪造 M0 的 `run_identity.json`**。
   - **步骤 2（app 加载侧双库路由）**：当前 `FullShotPredictor.__init__` 硬编码了 `group_dir(cat)` 且强制断言 `identity['config'] == CONFIG`（其中 `coreset: 0.1`, `crop: 224`）。后续实施时需在 `system_inference.py` 中为 `four_window_agg2` 模式增加 Bc(4) 库加载路径与独立 identity 校验分支（`center224` 仍严格加载 M0 库，四窗口模式加载 Bc(4) 库）。
   - **步骤 3（重标定参考阈值与端到端回归）**：使用 `splits/dev_182.json` 正常样本为 Bc(4) + Agg-2 (`K=256`) 重算 `app/system/reference_thresholds.json` 中 `four_window_agg2` 的 `t_p95` 与 `t_max`（同时更新对应 `bank_sha256`），并在 `holdout_421` 上验收宏平均指标恢复至 ~0.993+。

### 3.4 本机 CPU 建库耗时与内存可行性估算（ESTIMATED，基于实测微基准）

建库总耗时 = **四窗口特征提取** + **ApproximateGreedyCoresetSampler 采样**。本机（i5-1155G7, 4 线程, 14 GiB RAM）按两种口径估算如下：

| 类别 | 训练图 | 候选数 `N` | 目标数 `M` | 特征提取（按 exp4 含 FAISS 速率保守上界） | 特征提取（实测 ONNX 纯提取 `0.313 s/图`） | Coreset 采样（实测上游原版 `28.04 ms/步@700k`） | Coreset 采样（实测预计算范数等价优化 `11.86 ms/步@700k`） | 对照：RTX 3090 实测总耗时 (`exp2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `metal_nut` | 220 | 689,920 | 17,248 | 284.0 s | 68.8 s | 476.7 s | 201.6 s | 72.7 s |
| `screw` | 320 | 1,003,520 | 25,088 | 606.5 s | 100.1 s | 1,008.5 s | 426.6 s | 132.3 s |
| `cable` | 224 | 702,464 | 17,561 | 326.6 s | 70.1 s | 494.1 s | 209.0 s | 80.6 s |
| `transistor` | 213 | 667,968 | 16,699 | 296.4 s | 66.6 s | 446.8 s | 189.0 s | 74.4 s |
| `grid` | 264 | 827,904 | 20,697 | 430.3 s | 82.6 s | 686.4 s | 290.3 s | 95.9 s |
| **5 类合计** | **1,241** | **3,891,776** | **97,293** | **1,943.9 s (32.4 min)** | **388.2 s (6.5 min)** | **3,112.5 s (51.9 min)** | **1,316.5 s (21.9 min)** | **456.0 s (7.6 min)** |

- **综合 CPU 建库预估**：
  - **推荐本地路径（ONNX Legacy-BN 纯特征提取 + 预计算范数数学等价 Coreset）**：总计约 **28–30 分钟**（单类 `screw` 约 9 分钟，其余 4 类各 4–6 分钟）。
  - **严格原样上游 Coreset 路径（ONNX 纯提取 + 上游未改采样器）**：总计约 **58–60 分钟**（约 1 小时）；若用 PyTorch CPU 骨干代替 ONNX 提取，再额外增加约 10–15 分钟。
  - **纯按 exp4 速率保守上界（含推理期 FAISS 搜索开销）估算提取 + 上游原版 Coreset**：约 **84 分钟**（实际提取不含 FAISS 搜索，故远低于此上界）。
- **内存可行性**：本机 14 GiB RAM（空闲可用 ~11 GiB）；最大品类 `screw` 候选池 4.11 GB + 投影后 0.51 GB，逐类串行建库并每类后 `del pool; gc.collect()` 峰值内存预计 5.5–6.5 GB，**完全可在本机 CPU 独立完成，无需租用云端 GPU**。

---

## 四、本阶段产出清单

| 文件 | 说明 |
|---|---|
| `experiments/exp5_fw_bank_diagnosis/run_exp5_diagnosis.py` | Phase 0 诊断复现脚本（复用 `FullShotPredictor.predict_four_window` 与 exp4 指标函数） |
| `experiments/exp5_fw_bank_diagnosis/argmax_locations.csv` | 任务一保留集 421 张最大响应落点明细（7 列：`image_id,category,label,argmax_y,argmax_x,in_edge_band,agg2_score`） |
| `experiments/exp5_fw_bank_diagnosis/argmax_summary.json` | 任务一逐类/分标签边带落点率、Top-256 边带占比、exp4 一致性校验与中心区反事实诊断 |
| `experiments/exp5_fw_bank_diagnosis/dev_per_image_scores.csv` | 任务二开发集 182 张逐图分数明细 |
| `experiments/exp5_fw_bank_diagnosis/dev_results.json` | 任务二开发集 182 张逐类与宏平均四项指标及 Agg-0/Agg-1 诊断 |
| `experiments/exp5_fw_bank_diagnosis/SUMMARY.md` | 本诊断汇总报告 |
