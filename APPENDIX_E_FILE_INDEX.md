# Appendix E — File-level index

本索引覆盖仓库中 `experiments/`、`results/`、`scripts/`、`splits/` 的所有文件（按克隆时的 Git tree 生成）。实验目录说明界定研究问题；下表逐项列出路径和文件用途。逐图/逐样本 CSV、JSON 的具体字段由文件名及同目录 `SUMMARY.md` / `README.md` 说明。冻结记录与数据内容保持原样。

## Experiments

### `experiments/exp10_m0prime_e1e2/`

E1–E2：M0′ 中心库重建、交付切换及中心/四窗口同口径对照。

| 文件 | 用途 |
|---|---|
| [`SUMMARY.md`](<experiments/exp10_m0prime_e1e2/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`analyze_e1e2.py`](<experiments/exp10_m0prime_e1e2/analyze_e1e2.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`build_m0prime_banks.py`](<experiments/exp10_m0prime_e1e2/build_m0prime_banks.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`build_summary.json`](<experiments/exp10_m0prime_e1e2/build_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibrate_m0prime_thresholds.py`](<experiments/exp10_m0prime_e1e2/calibrate_m0prime_thresholds.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`calibration_m0prime_per_image_scores.csv`](<experiments/exp10_m0prime_e1e2/calibration_m0prime_per_image_scores.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`calibration_summary.json`](<experiments/exp10_m0prime_e1e2/calibration_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`dev182_per_image_scores.csv`](<experiments/exp10_m0prime_e1e2/dev182_per_image_scores.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`holdout421_per_image_scores.csv`](<experiments/exp10_m0prime_e1e2/holdout421_per_image_scores.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`results_e1e2.json`](<experiments/exp10_m0prime_e1e2/results_e1e2.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp11_e3e11/`

E3–E11 相关补充结果记录。

| 文件 | 用途 |
|---|---|
| [`e11_results.json`](<experiments/exp11_e3e11/e11_results.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp12_e7_perf/`

E7：分段推理、HTTP 端到端延迟和库切换成本测量。

| 文件 | 用途 |
|---|---|
| [`SUMMARY.md`](<experiments/exp12_e7_perf/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`bench_http_e2e.py`](<experiments/exp12_e7_perf/bench_http_e2e.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`bench_segmented.py`](<experiments/exp12_e7_perf/bench_segmented.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`bench_switch_memory.py`](<experiments/exp12_e7_perf/bench_switch_memory.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`dev182_segmented_meta.json`](<experiments/exp12_e7_perf/dev182_segmented_meta.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`dev182_segmented_raw.csv`](<experiments/exp12_e7_perf/dev182_segmented_raw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`frozen_assets_after.json`](<experiments/exp12_e7_perf/frozen_assets_after.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`frozen_assets_before.json`](<experiments/exp12_e7_perf/frozen_assets_before.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`holdout421_segmented_meta.json`](<experiments/exp12_e7_perf/holdout421_segmented_meta.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`holdout421_segmented_raw.csv`](<experiments/exp12_e7_perf/holdout421_segmented_raw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`http_e2e_meta.json`](<experiments/exp12_e7_perf/http_e2e_meta.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`http_e2e_raw.csv`](<experiments/exp12_e7_perf/http_e2e_raw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`power_guard.py`](<experiments/exp12_e7_perf/power_guard.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`render_summary.py`](<experiments/exp12_e7_perf/render_summary.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`snapshot_frozen_assets.py`](<experiments/exp12_e7_perf/snapshot_frozen_assets.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`summarize_e7.py`](<experiments/exp12_e7_perf/summarize_e7.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`summary_stats.json`](<experiments/exp12_e7_perf/summary_stats.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`switch_memory_all10.csv`](<experiments/exp12_e7_perf/switch_memory_all10.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`switch_memory_cold_bank.csv`](<experiments/exp12_e7_perf/switch_memory_cold_bank.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`switch_memory_raw.json`](<experiments/exp12_e7_perf/switch_memory_raw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp13_scaling_curve/`

E12：按训练样本比例构建双模式银行并评估样本规模曲线。

| 文件 | 用途 |
|---|---|
| [`.eval_cache/dev_182/tier_100/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_100/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_100/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_100/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_100/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_100/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_100/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_100/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_100/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_100/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_100/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_20/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_20/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_20/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_20/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_20/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_20/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_20/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_20/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_20/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_20/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_20/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_40/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_40/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_40/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_40/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_40/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_40/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_40/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_40/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_40/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_40/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_40/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_60/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_60/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_60/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_60/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_60/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_60/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_60/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_60/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_60/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_60/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_60/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_80/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_80/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_80/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_80/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_80/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_80/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_80/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_80/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/dev_182/tier_80/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/dev_182/tier_80/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/dev_182/tier_80/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_100/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_100/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_100/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_100/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_100/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_100/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_100/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_100/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_100/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_100/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_100/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_20/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_20/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_20/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_20/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_20/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_20/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_20/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_20/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_20/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_20/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_20/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_40/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_40/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_40/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_40/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_40/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_40/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_40/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_40/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_40/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_40/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_40/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_60/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_60/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_60/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_60/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_60/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_60/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_60/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_60/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_60/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_60/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_60/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_80/cable.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/cable.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_80/cable.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/cable.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_80/grid.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/grid.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_80/grid.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/grid.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_80/metal_nut.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/metal_nut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_80/metal_nut.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/metal_nut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_80/screw.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/screw.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_80/screw.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/screw.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`.eval_cache/holdout_421/tier_80/transistor.csv`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/transistor.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`.eval_cache/holdout_421/tier_80/transistor.json`](<experiments/exp13_scaling_curve/.eval_cache/holdout_421/tier_80/transistor.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`SUMMARY.md`](<experiments/exp13_scaling_curve/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`analyze_e12_scaling.py`](<experiments/exp13_scaling_curve/analyze_e12_scaling.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`banks/tier_100/cable/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/cable/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/cable/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/cable/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/cable/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/cable/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/cable/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/cable/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/grid/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/grid/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/grid/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/grid/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/grid/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/grid/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/grid/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/grid/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/metal_nut/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/metal_nut/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/metal_nut/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/metal_nut/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/metal_nut/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/metal_nut/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/metal_nut/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/metal_nut/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/screw/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/screw/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/screw/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/screw/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/screw/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/screw/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/screw/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/screw/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/transistor/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/transistor/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/transistor/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/transistor/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/transistor/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_100/transistor/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_100/transistor/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_100/transistor/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/cable/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/cable/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/cable/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/cable/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/cable/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/cable/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/cable/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/cable/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/grid/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/grid/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/grid/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/grid/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/grid/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/grid/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/grid/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/grid/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/metal_nut/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/metal_nut/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/metal_nut/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/metal_nut/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/metal_nut/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/metal_nut/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/metal_nut/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/metal_nut/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/screw/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/screw/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/screw/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/screw/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/screw/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/screw/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/screw/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/screw/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/transistor/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/transistor/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/transistor/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/transistor/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/transistor/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_20/transistor/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_20/transistor/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_20/transistor/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/cable/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/cable/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/cable/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/cable/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/cable/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/cable/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/cable/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/cable/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/grid/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/grid/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/grid/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/grid/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/grid/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/grid/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/grid/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/grid/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/metal_nut/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/metal_nut/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/metal_nut/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/metal_nut/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/metal_nut/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/metal_nut/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/metal_nut/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/metal_nut/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/screw/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/screw/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/screw/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/screw/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/screw/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/screw/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/screw/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/screw/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/transistor/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/transistor/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/transistor/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/transistor/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/transistor/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_40/transistor/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_40/transistor/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_40/transistor/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/cable/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/cable/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/cable/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/cable/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/cable/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/cable/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/cable/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/cable/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/grid/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/grid/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/grid/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/grid/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/grid/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/grid/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/grid/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/grid/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/metal_nut/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/metal_nut/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/metal_nut/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/metal_nut/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/metal_nut/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/metal_nut/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/metal_nut/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/metal_nut/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/screw/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/screw/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/screw/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/screw/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/screw/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/screw/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/screw/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/screw/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/transistor/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/transistor/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/transistor/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/transistor/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/transistor/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_60/transistor/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_60/transistor/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_60/transistor/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/cable/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/cable/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/cable/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/cable/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/cable/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/cable/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/cable/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/cable/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/grid/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/grid/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/grid/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/grid/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/grid/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/grid/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/grid/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/grid/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/metal_nut/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/metal_nut/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/metal_nut/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/metal_nut/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/metal_nut/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/metal_nut/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/metal_nut/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/metal_nut/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/screw/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/screw/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/screw/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/screw/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/screw/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/screw/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/screw/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/screw/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/transistor/bc4prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/transistor/bc4prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/transistor/bc4prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/transistor/bc4prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/transistor/m0prime/bank/bank.json`](<experiments/exp13_scaling_curve/banks/tier_80/transistor/m0prime/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`banks/tier_80/transistor/m0prime/run_identity.json`](<experiments/exp13_scaling_curve/banks/tier_80/transistor/m0prime/run_identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`build_e12_banks.py`](<experiments/exp13_scaling_curve/build_e12_banks.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`build_summary.json`](<experiments/exp13_scaling_curve/build_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`e12_macro_summary.csv`](<experiments/exp13_scaling_curve/e12_macro_summary.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`e12_per_category_summary.csv`](<experiments/exp13_scaling_curve/e12_per_category_summary.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`e12_scaling_summary.json`](<experiments/exp13_scaling_curve/e12_scaling_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`frozen_assets_after.json`](<experiments/exp13_scaling_curve/frozen_assets_after.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`frozen_assets_before.json`](<experiments/exp13_scaling_curve/frozen_assets_before.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`make_e12_splits.py`](<experiments/exp13_scaling_curve/make_e12_splits.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`nstar_criterion.md`](<experiments/exp13_scaling_curve/nstar_criterion.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`parity_check_tier80_dev182.json`](<experiments/exp13_scaling_curve/parity_check_tier80_dev182.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`parity_check_tier80_holdout421.json`](<experiments/exp13_scaling_curve/parity_check_tier80_holdout421.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`per_image_scores_tier_100_dev182.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_100_dev182.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_100_holdout421.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_100_holdout421.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_20_dev182.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_20_dev182.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_20_holdout421.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_20_holdout421.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_40_dev182.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_40_dev182.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_40_holdout421.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_40_holdout421.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_60_dev182.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_60_dev182.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_60_holdout421.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_60_holdout421.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_80_dev182.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_80_dev182.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tier_80_holdout421.csv`](<experiments/exp13_scaling_curve/per_image_scores_tier_80_holdout421.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`run_e12_eval.py`](<experiments/exp13_scaling_curve/run_e12_eval.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`snapshot_frozen_assets.py`](<experiments/exp13_scaling_curve/snapshot_frozen_assets.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`split_lists_nested.json`](<experiments/exp13_scaling_curve/split_lists_nested.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp14_e9_concurrency/`

E9：服务并发、排队行为、健康接口和日志观测。

| 文件 | 用途 |
|---|---|
| [`SUMMARY.md`](<experiments/exp14_e9_concurrency/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`bench_concurrency.py`](<experiments/exp14_e9_concurrency/bench_concurrency.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`frozen_assets_after.json`](<experiments/exp14_e9_concurrency/frozen_assets_after.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`frozen_assets_before.json`](<experiments/exp14_e9_concurrency/frozen_assets_before.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`per_request_records.csv`](<experiments/exp14_e9_concurrency/per_request_records.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_round_health.csv`](<experiments/exp14_e9_concurrency/per_round_health.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`summary.json`](<experiments/exp14_e9_concurrency/summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp16_e5_external/`

E5：十个外部 MVTec 类别验证及逐图评测结果。

| 文件 | 用途 |
|---|---|
| [`HYPOTHESIS.md`](<experiments/exp16_e5_external/HYPOTHESIS.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`calibration_bottle.json`](<experiments/exp16_e5_external/calibration_bottle.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_capsule.json`](<experiments/exp16_e5_external/calibration_capsule.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_carpet.json`](<experiments/exp16_e5_external/calibration_carpet.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_hazelnut.json`](<experiments/exp16_e5_external/calibration_hazelnut.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_leather.json`](<experiments/exp16_e5_external/calibration_leather.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_pill.json`](<experiments/exp16_e5_external/calibration_pill.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_summary.json`](<experiments/exp16_e5_external/calibration_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_tile.json`](<experiments/exp16_e5_external/calibration_tile.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_toothbrush.json`](<experiments/exp16_e5_external/calibration_toothbrush.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_wood.json`](<experiments/exp16_e5_external/calibration_wood.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`calibration_zipper.json`](<experiments/exp16_e5_external/calibration_zipper.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`per_image_scores_bottle.csv`](<experiments/exp16_e5_external/per_image_scores_bottle.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_capsule.csv`](<experiments/exp16_e5_external/per_image_scores_capsule.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_carpet.csv`](<experiments/exp16_e5_external/per_image_scores_carpet.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_hazelnut.csv`](<experiments/exp16_e5_external/per_image_scores_hazelnut.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_leather.csv`](<experiments/exp16_e5_external/per_image_scores_leather.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_pill.csv`](<experiments/exp16_e5_external/per_image_scores_pill.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_tile.csv`](<experiments/exp16_e5_external/per_image_scores_tile.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_toothbrush.csv`](<experiments/exp16_e5_external/per_image_scores_toothbrush.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_wood.csv`](<experiments/exp16_e5_external/per_image_scores_wood.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`per_image_scores_zipper.csv`](<experiments/exp16_e5_external/per_image_scores_zipper.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`summary.json`](<experiments/exp16_e5_external/summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp17_e6_fewshot/`

E6：few-shot 配对比较与 holdout 分组结果。

| 文件 | 用途 |
|---|---|
| [`dev_paired_bootstrap.json`](<experiments/exp17_e6_fewshot/dev_paired_bootstrap.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`e6_summary.json`](<experiments/exp17_e6_fewshot/e6_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`holdout_groups.csv`](<experiments/exp17_e6_fewshot/holdout_groups.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |

### `experiments/exp18_supplement/`

S1–S5：校准诊断、效应量、随机/分块比较、15 类宏平均及阶段定义补充。

| 文件 | 用途 |
|---|---|
| [`s1_calibration_diagnostics.csv`](<experiments/exp18_supplement/s1_calibration_diagnostics.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`s2_e5_effect_size_table.csv`](<experiments/exp18_supplement/s2_e5_effect_size_table.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`s3_random_vs_block_comparison.csv`](<experiments/exp18_supplement/s3_random_vs_block_comparison.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`s4_15class_macro_auroc.csv`](<experiments/exp18_supplement/s4_15class_macro_auroc.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`s5_e7_stage_redefinition.json`](<experiments/exp18_supplement/s5_e7_stage_redefinition.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`s5_e7_stage_redefinition_sub150.csv`](<experiments/exp18_supplement/s5_e7_stage_redefinition_sub150.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |

### `experiments/exp19_e8_robustness/`

E8：旋转/鲁棒性评估汇总。

| 文件 | 用途 |
|---|---|
| [`e8_per_category_summary.csv`](<experiments/exp19_e8_robustness/e8_per_category_summary.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |

### `experiments/exp20_e8b_rotation_padding/`

E8b：旋转与填充处理的补充评估。

| 文件 | 用途 |
|---|---|
| [`e8b_macro_summary.csv`](<experiments/exp20_e8b_rotation_padding/e8b_macro_summary.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |

### `experiments/exp21_e13_cpu_compare/`

E13：同一 CPU 上 PatchCore 与 AnomalyDINO 的性能和内存比较。

| 文件 | 用途 |
|---|---|
| [`e13_summary.json`](<experiments/exp21_e13_cpu_compare/e13_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp22_e12b_lowend/`

E12b：低端设备补充测量。

| 文件 | 用途 |
|---|---|
| [`e12b_summary.json`](<experiments/exp22_e12b_lowend/e12b_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp24_e13_fullbank/`

E13 补充：AnomalyDINO 全量参考库构建、计时和内存测量。

| 文件 | 用途 |
|---|---|
| [`SUMMARY.md`](<experiments/exp24_e13_fullbank/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`anomalydino_banks/banks_meta.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/banks_meta.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/metal_nut/bank/bank.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/metal_nut/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/metal_nut/build_meta.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/metal_nut/build_meta.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/metal_nut/identity.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/metal_nut/identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/metal_nut/references.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/metal_nut/references.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/screw/bank/bank.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/screw/bank/bank.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/screw/build_meta.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/screw/build_meta.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/screw/identity.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/screw/identity.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`anomalydino_banks/screw/references.json`](<experiments/exp24_e13_fullbank/anomalydino_banks/screw/references.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`bench_e13_fullbank_worker.py`](<experiments/exp24_e13_fullbank/bench_e13_fullbank_worker.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`dev182_e13_fullbank_per_image_timing.csv`](<experiments/exp24_e13_fullbank/dev182_e13_fullbank_per_image_timing.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`e13_fullbank_comparison_table.csv`](<experiments/exp24_e13_fullbank/e13_fullbank_comparison_table.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`e13_fullbank_summary.json`](<experiments/exp24_e13_fullbank/e13_fullbank_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`frozen_assets_after.json`](<experiments/exp24_e13_fullbank/frozen_assets_after.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`frozen_assets_before.json`](<experiments/exp24_e13_fullbank/frozen_assets_before.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`meta_anomalydino_metal_nut_pytorch.json`](<experiments/exp24_e13_fullbank/meta_anomalydino_metal_nut_pytorch.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`meta_anomalydino_screw_pytorch.json`](<experiments/exp24_e13_fullbank/meta_anomalydino_screw_pytorch.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`peak_memory_records.csv`](<experiments/exp24_e13_fullbank/peak_memory_records.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`prepare_fullbank.py`](<experiments/exp24_e13_fullbank/prepare_fullbank.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`raw_anomalydino_metal_nut_pytorch.csv`](<experiments/exp24_e13_fullbank/raw_anomalydino_metal_nut_pytorch.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`raw_anomalydino_screw_pytorch.csv`](<experiments/exp24_e13_fullbank/raw_anomalydino_screw_pytorch.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`register_manifest.py`](<experiments/exp24_e13_fullbank/register_manifest.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`resume_screw_r3.py`](<experiments/exp24_e13_fullbank/resume_screw_r3.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`run_e13_fullbank.py`](<experiments/exp24_e13_fullbank/run_e13_fullbank.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`snapshot_frozen_assets.py`](<experiments/exp24_e13_fullbank/snapshot_frozen_assets.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |
| [`summarize_e13_fullbank.py`](<experiments/exp24_e13_fullbank/summarize_e13_fullbank.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |

### `experiments/exp25_field_recalib_sim/`

E25：现场阈值重标定事后探索仿真及其冻结方法。

| 文件 | 用途 |
|---|---|
| [`METHOD.md`](<experiments/exp25_field_recalib_sim/METHOD.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`SUMMARY.md`](<experiments/exp25_field_recalib_sim/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`sim_summary.json`](<experiments/exp25_field_recalib_sim/sim_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

### `experiments/exp5_fw_bank_diagnosis/`

E0 阶段诊断：四窗口/中心共享库表现与建库路径摸底。

| 文件 | 用途 |
|---|---|
| [`SUMMARY.md`](<experiments/exp5_fw_bank_diagnosis/SUMMARY.md>) | 实验总结、冻结方法/假设或判定规则文档。 |
| [`argmax_locations.csv`](<experiments/exp5_fw_bank_diagnosis/argmax_locations.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`argmax_summary.json`](<experiments/exp5_fw_bank_diagnosis/argmax_summary.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`dev_per_image_scores.csv`](<experiments/exp5_fw_bank_diagnosis/dev_per_image_scores.csv>) | 逐图、逐轮或汇总表格数据；文件名标明指标、类别或划分。 |
| [`dev_results.json`](<experiments/exp5_fw_bank_diagnosis/dev_results.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |
| [`run_exp5_diagnosis.py`](<experiments/exp5_fw_bank_diagnosis/run_exp5_diagnosis.py>) | 执行/分析脚本；文件名标明操作或分析对象。 |

### `experiments/exp8_pb_bank_thresholds/`

E0 阶段：bank 阈值评估及固定数据划分清单。

| 文件 | 用途 |
|---|---|
| [`split_lists.json`](<experiments/exp8_pb_bank_thresholds/split_lists.json>) | 结构化实验结果、配置、元数据、身份校验或快照；文件名标明用途。 |

## Results

统一结果登记中心、冻结配置、银行版本说明、审计日志和复现表格。`tables/` 下每个文件均由其文件名标识论文表/图或数据划分；`_eval_*` 是评测载荷，`repro_run_summary.json` 是一次运行摘要。

| 文件 | 用途 |
|---|---|
| [`results/final/README.md`](<results/final/README.md>) | 结果登记与目录/字段/流程说明。 |
| [`results/final/bank_versions.md`](<results/final/bank_versions.md>) | 冻结银行版本及 SHA-256/版本溯源表。 |
| [`results/final/banks_config.json`](<results/final/banks_config.json>) | 活动银行选择、阈值路径与资产 SHA-256 配置。 |
| [`results/final/frozen_config.json`](<results/final/frozen_config.json>) | 冻结实验口径配置。 |
| [`results/final/holdout_access_log.jsonl`](<results/final/holdout_access_log.jsonl>) | holdout 读取审计日志。 |
| [`results/final/manifest.json`](<results/final/manifest.json>) | 论文实验结果登记 manifest。 |
| [`results/final/tables/_eval_dev182.json`](<results/final/tables/_eval_dev182.json>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/_eval_holdout421.json`](<results/final/tables/_eval_holdout421.json>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/dev182_per_image_scores.csv`](<results/final/tables/dev182_per_image_scores.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/example_images_retest.csv`](<results/final/tables/example_images_retest.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/fig5_15_holdout421_agg0_vs_agg2.csv`](<results/final/tables/fig5_15_holdout421_agg0_vs_agg2.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/gt_border_coverage_per_image.csv`](<results/final/tables/gt_border_coverage_per_image.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/gt_border_coverage_summary.csv`](<results/final/tables/gt_border_coverage_summary.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/holdout421_per_image_scores.csv`](<results/final/tables/holdout421_per_image_scores.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/online_paired_comparison_bootstrap.csv`](<results/final/tables/online_paired_comparison_bootstrap.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/repro_run_summary.json`](<results/final/tables/repro_run_summary.json>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/sec5_4_3_dev182_main.csv`](<results/final/tables/sec5_4_3_dev182_main.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/table5_6_holdout421_main.csv`](<results/final/tables/table5_6_holdout421_main.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/table5_7_holdout421_threshold_transfer.csv`](<results/final/tables/table5_7_holdout421_threshold_transfer.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/table5_7_holdout421_threshold_transfer_per_category.csv`](<results/final/tables/table5_7_holdout421_threshold_transfer_per_category.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |
| [`results/final/tables/table5_8_dev182_agg_ablation.csv`](<results/final/tables/table5_8_dev182_agg_ablation.csv>) | 复现生成的表格、逐图评测载荷或运行摘要；具体目标见文件名。 |

## Scripts

| 文件 | 用途/状态 |
|---|---|
| [`scripts/reproduce_all.sh`](<scripts/reproduce_all.sh>) | 五步端到端入口：冻结资产核验、已发布评分载荷与 split 对拍、先登记 holdout 访问、核验 holdout 评分载荷、按 SHA-256 恢复已发布 CSV。无原始 MVTec AD 图像时不执行新推理。 |
| [`scripts/repro_eval_configured.py`](<scripts/repro_eval_configured.py>) | 核验配置资产及已发布的逐图评分载荷与公开 split ID/标签；不伪称重新推理。 |
| [`scripts/log_holdout_access.py`](<scripts/log_holdout_access.py>) | 读取 holdout 评分载荷前，向 JSONL 追加 report-only 访问记录。 |
| [`scripts/export_thesis_tables.py`](<scripts/export_thesis_tables.py>) | 校验运行摘要列出的 CSV SHA-256 并恢复 12 张已发布表格；不会重算指标。 |

## Splits

| 文件 | 用途 |
|---|---|
| [`splits/dev_182.json`](<splits/dev_182.json>) | 开发/决策集图像索引。 |
| [`splits/holdout_421.json`](<splits/holdout_421.json>) | 仅供最终报告的保留集图像索引。 |
| [`splits/manifest_summary.json`](<splits/manifest_summary.json>) | split manifest 汇总及来源元数据。 |
| [`splits/model_assets.sha256`](<splits/model_assets.sha256>) | 模型资产校验和清单。 |
| [`splits/test_full_603.json`](<splits/test_full_603.json>) | 603 张全测试样本索引。 |
| [`splits/train_val_only_manifest.csv`](<splits/train_val_only_manifest.csv>) | 训练/验证样本来源及划分清单。 |
