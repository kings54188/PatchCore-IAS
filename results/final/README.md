# 论文结果登记与一键复现体系 (`results/final/`)

本目录是本论文自 **E0** 起建立的统一结果登记中心与可复现表格产出区。后续所有实验（如 E1 构建 `M0'` 及后续补强/消融实验）均挂载在本体系之下。

---

## 一、目录结构

```text
results/final/
├── README.md                  # 本说明文档
├── frozen_config.json         # 冻结口径（骨干、预处理、Agg-2 K=256、Bc(4)、划分与种子 SHA-256）
├── banks_config.json          # 当前复现脚本读取的库集合与阈值配置（默认 center=M0, four_window=Bc(4)'）
├── bank_versions.md           # 全部特征库版本总表（M0、Bc(4) 100% 3090 归档、Bc(4)-full100、Bc(4)'、M0' planned）
├── manifest.json              # 论文迄今全部实验结果登记清单（含负向结果与归档参考）
├── holdout_access_log.jsonl   # 保留集 splits/holdout_421.json 每次读取的审计日志（JSON Lines）
└── tables/                    # scripts/reproduce_all.sh 一键生成的论文表格 CSV 与运行摘要
    ├── sec5_4_3_dev182_main.csv                          # 第 5.4.3 / 5.4.4 节 dev_182 方案 A vs 方案 C 主表
    ├── table5_6_holdout421_main.csv                      # 表 5.6 holdout_421 方案 A vs 方案 C 主表
    ├── table5_7_holdout421_threshold_transfer.csv        # 表 5.7 holdout_421 阈值迁移宏平均汇总
    ├── table5_7_holdout421_threshold_transfer_per_category.csv  # 表 5.7 逐类 t_p95 / t_max 迁移明细
    ├── table5_8_dev182_agg_ablation.csv                  # 表 5.8 dev_182 Agg-0/1/2(K=64/256) 对照表
    ├── fig5_15_holdout421_agg0_vs_agg2.csv               # 图 5.15 / 表 E4 阶段 2 holdout_421 确认对照表
    ├── online_paired_comparison_bootstrap.csv            # 中心 vs 四窗口在线配对对照（2000 次分层 Bootstrap 95% CI）
    ├── gt_border_coverage_summary.csv                    # 边带缺陷像素占比逐类与宏平均汇总（256 / 原图双域）
    ├── gt_border_coverage_per_image.csv                  # 401 张异常图逐图边带像素占比明细
    ├── example_images_retest.csv                         # 7 张论文具名示例图双模式重测表（图 4.3/5.13/5.14、表 5.5）
    ├── dev182_per_image_scores.csv                       # 182 张开发集逐图双模式分数与阈值判定
    ├── holdout421_per_image_scores.csv                   # 421 张保留集逐图双模式分数与阈值判定
    ├── _eval_dev182.json / _eval_holdout421.json         # 中间结构化评测载荷
    └── repro_run_summary.json                            # 本次复现审计摘要（库 SHA-256、耗时、一致性校验与产出清单）
```

配套复现脚本位于仓库根目录 `scripts/`：
- `scripts/log_holdout_access.py`：保留集读取审计日志工具
- `scripts/repro_eval_configured.py`：读取 `banks_config.json` 与 `frozen_config.json` 的配置驱动评测薄封装（默认路径直调 `app/src/adrepro/system_inference.py` 的 `FullShotPredictor`，切换非默认库目录时自动加载指定目录并核验 SHA-256，复用 `exp9`/`exp4`/`exp7` 既有评测逻辑，不改动 `app/` 与既有实验产物）
- `scripts/export_thesis_tables.py`：由评测载荷统一导出全部论文表格 CSV 并执行一致性校验
- `scripts/reproduce_all.sh`：一键端到端复现总入口

---

## 二、冻结口径与纪律红线

所有冻结参数以 `results/final/frozen_config.json` 为唯一真值源：
1. **算法与评分**：`wide_resnet50_2`（`IMAGENET1K_V1`，Legacy-BN `v1_legacy_43_129_0`），四窗口汇池库 `Bc(4)`（`TILES_C = [(0,0),(32,0),(0,32),(32,32)]`），融合画布评分固定 **`Agg-2 K=256`**。
2. **数据划分与种子**：`splits/dev_182.json`（182 张）与 `splits/holdout_421.json`（421 张）划分锁死；80/20 `train/good` 留出标定固定 **`seed=42`**（`experiments/exp8_pb_bank_thresholds/split_lists.json`）；Coreset 采样固定 `seed=0`、`use_backbone_rng_offset=True`。
3. **保留集纪律**：`splits/holdout_421.json` **仅作最终报告**，严禁用于任何超参、模型、库或阈值选择；**每次读取保留集标签前必须先调用 `scripts/log_holdout_access.py` 登记**。
4. **诚实登记**：结果与预期或假设不符时（如 `exp4` 在线复用 M0 库边带退化、`exp8` 80% 建库在 `screw` 保留集排序略降），必须保留登记在 `manifest.json`，严禁丢弃或覆盖。

---

## 三、`manifest.json` 字段说明与新增登记方法

### 3.1 记录字段规范

`manifest.json` 的 `records` 数组中每条记录均包含以下字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `result_id` | `string` | 唯一结果编号，建议格式 `<exp_id>_<target>_<split>`（如 `e1_m0_prime_dev182`） |
| `experiment_stage` | `string` | 实验阶段与简短中文描述 |
| `paper_ref` | `list[string] \| null` | 对应论文表/图/节编号（按该实验 `SUMMARY.md` 说法填写，无对应表图写 `null`） |
| `result_files` | `list[string]` | 仓库相对路径列表（指向 JSON/CSV/SUMMARY 等原始只读产物，不复制修改原产物） |
| `git_commit` | `string \| null` | 运行时 `git rev-parse HEAD` 完整 40 位哈希（历史早于建仓者填 `null` 并附 `git_commit_note`） |
| `git_dirty` | `bool` | 运行时工作区是否存在未提交改动（可选补充审计字段） |
| `bank_id` | `string \| list[string]` | 使用的特征库 ID（须在 `bank_versions.md` 中有对应条目） |
| `bank_sha256` | `object` | 逐类 `bank.npy` 完整 64 位 SHA-256（双库实验按 `bank_id` 分组列出） |
| `config` | `object` | 包含 `mode`（运行模式）、`agg_method`（聚合方式）、`threshold_source`（阈值来源）及 `backend` |
| `seed` | `object` | 包含 `coreset_seed`、`split_seed`（及可选 `bootstrap_base_seed`） |
| `run_date` | `string` | 运行日期 `YYYY-MM-DD`（同时可记录精确 `run_window`） |
| `dataset_tag` | `string` | 数据集标签，枚举：`dev` / `holdout` / `external` / `train` / `train_calib` |
| `dataset_detail` | `string` | 样本量与切分文件说明 |
| `status` | `string` | 如 `active_delivered`、`archived_cpu_100pct`、`archived_reference`、`registered_negative_finding`、`registered_diagnosis` |
| `notes` | `string` | 关键指标、异常发现与一致性核对摘要 |

### 3.2 新增实验登记步骤（供 E1 及后续任务使用）

1. **建库类任务（如 E1 建立 `M0'`）**：
   - 将新库原子写入独立目录（不覆盖冻结 M0 或已有交付库）；
   - 在 `results/final/bank_versions.md` 中将 `M0'` 状态由 `planned` 更新为实际状态，并逐类填入实测 `bank.npy` SHA-256、向量数、构建机/精度/数据比例/seed。
2. **评测与保留集审计**：
   - 开发集实验只读 `splits/dev_182.json`；
   - 若需读取 `splits/holdout_421.json` 标签，运行前务必先执行：
     ```bash
     .venv-cpu/bin/python scripts/log_holdout_access.py \
       --script "<脚本相对路径>" \
       --purpose "<本次报告用途说明>"
     ```
3. **登记到 `manifest.json`**：
   - 按上表字段向 `results/final/manifest.json` 的 `records` 末尾追加新记录（按 `dev` / `holdout` / `train_calib` 分开登记）；
   - 若要以新库重新生成全套论文表格，更新 `results/final/banks_config.json`（或另建配置 JSON 并通过 `--banks-config` 传入）后运行一键复现脚本。

---

## 四、一键复现命令与 E0 实测验证记录

### 4.1 复现命令

```bash
# 1. 全量一键复现（默认读取 results/final/banks_config.json，输出全部 CSV 到 results/final/tables/）
bash scripts/reproduce_all.sh

# 2. 指定自定义库集合配置（如 E1 切换 center=M0' 后）与输出目录
bash scripts/reproduce_all.sh \
  --banks-config results/final/banks_config.json \
  --out-dir results/final/tables

# 3. 仅校验冻结资产与配置库 SHA-256（不跑推理、不触碰保留集）
.venv-cpu/bin/python scripts/repro_eval_configured.py --split verify_only

# 4. 手动记录一次保留集读取（脚本名、用途）
.venv-cpu/bin/python scripts/log_holdout_access.py \
  --script "scripts/your_eval.py" \
  --purpose "报告用途说明 (report-only)"
```

### 4.2 E0 完整端到端实测结果（`VERIFIED`，2026-12-07）

- **执行命令**：`bash scripts/reproduce_all.sh`
- **库配置**：`results/final/banks_config.json`（`center=M0`, `four_window=Bc(4)'`, `thresholds=app/system/reference_thresholds.json`）
- **总耗时**：**`1,884 s`**（`31m 24s`；其中 `dev_182` `565.1 s`、`holdout_421` `1,307.4 s`、资产核验与 CSV 导出约 `11.5 s`）
- **资产完整性**：35 项冻结与配置资产运行前后 SHA-256 **100% 零改动**（`all_assets_unchanged = true`）
- **逐图一致性校验（vs 既有 `exp4`/`exp8`/`exp9` 产物）**：
  - `dev_182` 四窗口（182 张，Agg-2/Agg-0/Agg-1）vs `exp8`：`max_abs_diff = 0.0`（PASS）
  - `holdout_421` 四窗口（421 张，Agg-2/Agg-0/Agg-1）vs `exp8`：`max_abs_diff = 0.0`（PASS）
  - `holdout_421` 中心模式（421 张）vs `exp4`：`max_abs_diff = 0.0`（PASS）
  - `dev_182` 与 `holdout_421` 双模式（603 张）vs `exp9`：`max_abs_diff = 0.0`（PASS）
- **保留集日志**：`results/final/holdout_access_log.jsonl` 已按规在 Step 3 写入 `backfilled=false` 的实时访问记录（累计 6 条：5 条历史回填 + 1 条 E0 复现）。
- **产出 CSV 清单（12 张 CSV + `repro_run_summary.json`）**：
  - `results/final/tables/sec5_4_3_dev182_main.csv`（14 行）
  - `results/final/tables/table5_6_holdout421_main.csv`（12 行）
  - `results/final/tables/table5_7_holdout421_threshold_transfer.csv`（4 行）
  - `results/final/tables/table5_7_holdout421_threshold_transfer_per_category.csv`（20 行）
  - `results/final/tables/table5_8_dev182_agg_ablation.csv`（4 行）
  - `results/final/tables/fig5_15_holdout421_agg0_vs_agg2.csv`（6 行）
  - `results/final/tables/online_paired_comparison_bootstrap.csv`（36 行）
  - `results/final/tables/gt_border_coverage_summary.csv`（12 行）
  - `results/final/tables/gt_border_coverage_per_image.csv`（401 行）
  - `results/final/tables/example_images_retest.csv`（7 行）
  - `results/final/tables/dev182_per_image_scores.csv`（182 行）
  - `results/final/tables/holdout421_per_image_scores.csv`（421 行）
  - `results/final/tables/repro_run_summary.json`
