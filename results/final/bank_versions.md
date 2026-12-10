# PatchCore 特征库版本总表 (`bank_versions.md`)

> 本表统一登记本论文及系统涉及的全部五类（`metal_nut` / `screw` / `cable` / `transistor` / `grid`）特征库版本、仓库内落盘状态、构建机/浮点精度/数据比例/随机种子，以及逐类向量数与 `bank.npy` SHA-256。所有在库文件的 SHA-256 均于 2026-12-07 实测核验通过（`VERIFIED`）。

## 一、库版本总览

| `bank_id` | 模式 / 汇池方式 | 状态 | 仓库路径 / 可用性 | 构建机 | 浮点精度与骨干口径 | 训练数据比例（5 类合计） | 核心集目标容量 | 随机种子 |
|---|---|---|---|---|---|---|---|---|
| **`M0`** | 中心裁剪 `center224` | **已归档**（冻结只读，E1 起由 `M0'` 替换交付） | `app/artifacts/m0-metal-nut-20261109-1045/metal_nut/bank/` 与 `app/artifacts/stage-d-20261109/returned/results/<cat>/bank/`（5/5 在库，15/15 文件零改动） | 云端 NVIDIA GeForce RTX 4090（FAISS GPU，2026-11-09） | PyTorch CUDA（`bank.npy` 为 `float32`，Legacy-BN `v1_legacy_43_129_0`） | `100% train/good`（1,241 张），10% 核心集 | 97,293 向量（每类 10%） | `coreset_seed=0`，无留出切分 |
| **`Bc(4) 100%`** (`Bc(4)_3090_100pct`) | 四窗口汇池 `Bc(4)` | **历史归档参考**（仓库缺原始 `.npy`） | **仓库内无正式 `.npy` 库文件**，仅保留离线评估产物（`experiments/v2-3090-suite-conclusions/results_v2_bundle/cloud_final/`）及元数据哈希记录（`repo_facts.json`、`exp2_cost_3090.json`）；详注见下文 | 云端 NVIDIA GeForce RTX 3090（24 GiB，CUDA 12.8，PyTorch `2.7.0+cu128`） | PyTorch CUDA `tf32_mode="archive"`（`matmul.allow_tf32=False`, `cudnn.allow_tf32=True`，`bank.npy` 为 `float32`，Legacy-BN `v1_legacy_43_129_0`） | `100% train/good`（1,241 张 × 4 窗 = 3,891,776 候选 patch），等容量 `≈2.500%` | 97,293 向量（与 M0 精确等容量） | `coreset_seed=0`（`use_backbone_rng_offset=True`），无留出切分 |
| **`Bc(4)-full100`** | 四窗口汇池 `Bc(4)` | **CPU 100% 归档**（Exp6/Exp7） | `app/artifacts/bc4-fourwindow-full100/<cat>/bank/`（5/5 在库，15/15 文件 SHA-256 核验一致） | 本机 CPU（`Intel i5-1155G7 @ 2.50GHz`, 4 线程, 14 GiB RAM, 2026-12-07） | ONNX Runtime CPU 纯 `FP32`（`wide_resnet50_2_legacy_bn_l2l3.onnx`，Legacy-BN `v1_legacy_43_129_0`） | `100% train/good`（1,241 张 × 4 窗 = 3,891,776 候选 patch），等容量 `≈2.500%` | 97,293 向量（与 M0 精确等容量） | `coreset_seed=0`（`use_backbone_rng_offset=True`），无留出切分 |
| **`Bc(4)'`** | 四窗口汇池 `Bc(4)` | **交付中**（Exp8 P-B） | `app/artifacts/bc4-fourwindow/<cat>/bank/`（5/5 在库，15/15 文件 SHA-256 核验一致） | 本机 CPU（`Intel i5-1155G7 @ 2.50GHz`, 4 线程, 14 GiB RAM, 2026-12-07） | ONNX Runtime CPU 纯 `FP32`（`wide_resnet50_2_legacy_bn_l2l3.onnx`，Legacy-BN `v1_legacy_43_129_0`） | `80% train/good`（992 张 × 4 窗 = 3,110,912 候选 patch；余 20% = 249 张留出标定阈值），等容量 `≈3.125%` | 97,293 向量（与 M0 精确等容量） | `coreset_seed=0`（`use_backbone_rng_offset=True`），`split_seed=42` |
| **`M0'`** | 中心裁剪 `center224` (`m0prime_center224`) | **交付中**（E1 / Exp10） | `app/artifacts/m0prime-centre/<cat>/bank/`（5/5 在库，15/15 文件 SHA-256 核验一致） | 本机 CPU（`Intel i5-1155G7 @ 2.50GHz`, 4 线程, 14 GiB RAM, 2026-12-07） | ONNX Runtime CPU 纯 `FP32`（`wide_resnet50_2_legacy_bn_l2l3.onnx`，Legacy-BN `v1_legacy_43_129_0`） | `80% train/good`（992 张 × 1 窗 = 777,728 候选 patch；余 20% = 249 张留出标定阈值），等容量 `≈12.500%` | 97,293 向量（与 M0 精确等容量） | `coreset_seed=0`（`use_backbone_rng_offset=True`），`split_seed=42`（与 `Bc(4)'` 共享留出划分） |

> **关于 `Bc(4) 100%`（3090 归档原库）缺失与来源的如实说明**：
> 1. 经 Exp5 全盘检索全部 `.npy` / `.npz` / `bank.json` 与归档包确认：**本仓库内不存在 3090 正式全量 `Bc(4) 100%` 特征库文件**（原始云端路径为 `bundle/assets/arm_c_seed0/<cat>/bank/bank.npy`，源批次为 `e1_1_pilot` [`grid`/`cable`]、`e1_2_screw` [`screw`] 与 `stage5_fiveclass_ac` [`metal_nut`/`transistor`]，归档整理时仅带回了离线统计结果，未将 398.5 MB 原库文件拷入仓库）。
> 2. 仓库内 `experiments/archive/exeriment2/v2-3090-suite-20261128/results_v2_bundle/dryrun/exp2_banks_tmp/*_arm_C_bank.npy` 为每类仅 2 张图的 dry-run 调试临时文件（shape `(627, 1024)`），**绝非正式 3090 原库**。
> 3. 下表所列 `Bc(4) 100%` 3090 原库逐类 `bank.npy` SHA-256 均直接引自仓库已有元数据文件 `experiments/v2-3090-suite-conclusions/results_v2_bundle/repo_facts.json`（`archived_bank_evidence.arm_c_seed0`），并与同目录 `cloud_final/exp2_cost_3090.json`（`per_category.<cat>.C.tmp_bank_sha256`）逐类核对完全一致。

---

## 二、逐类详细版本表（向量数、SHA-256、构建机/精度/比例/Seed）

### 2.1 `M0`（中心裁剪 `center224`，已归档，冻结只读；E1 起由 `M0'` 替换交付）

- **构建机 / 精度**：云端 RTX 4090 / PyTorch CUDA（Legacy-BN `v1_legacy_43_129_0`，`float32` 存储）
- **数据比例 / Seed**：`100% train/good`（1,241 张，10% 核心集）/ `coreset_seed=0`, `split_seed=N/A`

| 类别 | `train/good` 图数 | 向量数 (`shape`) | `bank.npy` 字节数 | `bank.npy` SHA-256（实测 `VERIFIED`） | 仓库路径 |
|---|---:|---:|---:|---|---|
| `metal_nut` | 220 | 17,248 × 1024 | 70,647,936 | `acf411cc91e36a9b804a805db2ba5bc4d715fd4f4ad8003ffd933b43ac0ae51f` | `app/artifacts/m0-metal-nut-20261109-1045/metal_nut/bank/bank.npy` |
| `screw` | 320 | 25,088 × 1024 | 102,760,576 | `db9159a84bf0c93308b4c9d92ec5d6f46365531f78c09029756ac525c83061e6` | `app/artifacts/stage-d-20261109/returned/results/screw/bank/bank.npy` |
| `cable` | 224 | 17,561 × 1024 | 71,929,984 | `4cdd2859c0e6dfed1851d436eeb40e12e6ef9ce83989b8573216ba7067faea65` | `app/artifacts/stage-d-20261109/returned/results/cable/bank/bank.npy` |
| `transistor` | 213 | 16,699 × 1024 | 68,399,232 | `39931ae3c0331b129da8ae95ac70574abfa34b505316cde5b6fd5b498059b8c9` | `app/artifacts/stage-d-20261109/returned/results/transistor/bank/bank.npy` |
| `grid` | 264 | 20,697 × 1024 | 84,775,040 | `e89ee387c7f9d4401a0510abb60c42fe11df7db48492ce0e36a280813c7c7605` | `app/artifacts/stage-d-20261109/returned/results/grid/bank/bank.npy` |
| **合计** | **1,241** | **97,293 × 1024** | **398,512,768** | — | 5/5 在库 |

### 2.2 `Bc(4) 100%`（归档 3090 原库 — 仓库仅存离线结果与哈希元数据，无 `.npy` 文件）

- **构建机 / 精度**：云端 NVIDIA GeForce RTX 3090 / PyTorch CUDA `tf32_mode="archive"`（`matmul.allow_tf32=False`, `cudnn.allow_tf32=True`，Legacy-BN `v1_legacy_43_129_0`）
- **数据比例 / Seed**：`100% train/good`（1,241 张 × 4 窗，等容量 `≈2.500%`）/ `coreset_seed=0` (`use_backbone_rng_offset=True`), `split_seed=N/A`
- **缺失说明**：原始 `bank.npy` 未入库；下述哈希来源于 `experiments/v2-3090-suite-conclusions/results_v2_bundle/repo_facts.json` 与 `cloud_final/exp2_cost_3090.json`。

| 类别 | `train/good` 图数 | 向量数 (`shape`) | `bank.npy` SHA-256（来自归档元数据） | 原始云端归档批次（库文件当前不在仓库） |
|---|---:|---:|---|---|
| `metal_nut` | 220 | 17,248 × 1024 | `2a4b2e221b4028c5db2e3de8f130a079253befcdd72be46a4ae06cdc7b7faf82` | `stage5_fiveclass_ac/metal_nut/arm_C`（仓库缺失 `.npy`） |
| `screw` | 320 | 25,088 × 1024 | `f9c78c82f20ba2d367160bd1d409e86f8af0b7e19f2205896a83261da7dedafb` | `e1_2_screw/screw/arm_C`（仓库缺失 `.npy`） |
| `cable` | 224 | 17,561 × 1024 | `59b468fdb9ef05b7283a7efcc3fa72f91ff743c20addd1c2b65fbebff0ab8748` | `e1_1_pilot/cable/arm_C`（仓库缺失 `.npy`） |
| `transistor` | 213 | 16,699 × 1024 | `94da60c986e12383fc99ad34933bec1892ed39c270566e171ebfb54a9153c440` | `stage5_fiveclass_ac/transistor/arm_C`（仓库缺失 `.npy`） |
| `grid` | 264 | 20,697 × 1024 | `5f9bbc3b6a819702336d2b736addcea1ae89df84c84078c4630121c015f352b6` | `e1_1_pilot/grid/arm_C`（仓库缺失 `.npy`） |
| **合计** | **1,241** | **97,293 × 1024** | — | 仅存离线评估结果 |

### 2.3 `Bc(4)-full100`（CPU 纯 FP32 重建，Exp6/Exp7 归档）

- **构建机 / 精度**：本机 CPU (`Intel i5-1155G7`, 4 线程) / ONNX Runtime CPU 纯 `FP32`（`wide_resnet50_2_legacy_bn_l2l3.onnx`）
- **数据比例 / Seed**：`100% train/good`（1,241 张 × 4 窗，等容量 `≈2.500%`）/ `coreset_seed=0` (`use_backbone_rng_offset=True`), `split_seed=N/A`

| 类别 | `train/good` 图数 | 精确 `coreset_ratio` | 向量数 (`shape`) | `bank.npy` SHA-256（实测 `VERIFIED`） | 仓库路径 |
|---|---:|---:|---:|---|---|
| `metal_nut` | 220 | `0.02500072` | 17,248 × 1024 | `53e48e40196170ad3f155f7620dde6e5fb49a39a4ac76bd7bd014c473aecf263` | `app/artifacts/bc4-fourwindow-full100/metal_nut/bank/bank.npy` |
| `screw` | 320 | `0.02500050` | 25,088 × 1024 | `8bac6ed5df095476d2eaf300e02e1e2407ff66b9784fbd3b468c572980079784` | `app/artifacts/bc4-fourwindow-full100/screw/bank/bank.npy` |
| `cable` | 224 | `0.02499986` | 17,561 × 1024 | `5f75c7f8fa7bac1985e7f1b1cfc6f11bb330e63def84085e75a253fa2e24c2b5` | `app/artifacts/bc4-fourwindow-full100/cable/bank/bank.npy` |
| `transistor` | 213 | `0.02500045` | 16,699 × 1024 | `e84e10f828da852aa49c8e229b5f23a75dd78f04a0b8b5e7a69525ca96729d4c` | `app/artifacts/bc4-fourwindow-full100/transistor/bank/bank.npy` |
| `grid` | 264 | `0.02499988` | 20,697 × 1024 | `dc0df9da15ac53e76e9373fbaa5c558d30785c2881ea8ff4f0c0490556f1cca6` | `app/artifacts/bc4-fourwindow-full100/grid/bank/bank.npy` |
| **合计** | **1,241** | **≈ 2.500%** | **97,293 × 1024** | — | 5/5 在库 |

### 2.4 `Bc(4)'`（80% 留出法重建，当前交付库，Exp8 P-B）

- **构建机 / 精度**：本机 CPU (`Intel i5-1155G7`, 4 线程) / ONNX Runtime CPU 纯 `FP32`（`wide_resnet50_2_legacy_bn_l2l3.onnx`）
- **数据比例 / Seed**：`80% train/good` 建库（992 张 × 4 窗，等容量 `≈3.125%`）+ `20% train/good` 留出标定（249 张）/ `coreset_seed=0` (`use_backbone_rng_offset=True`), `split_seed=42`

| 类别 | 建库图数 (80%) / 标定图数 (20%) | 精确 `coreset_ratio` | 向量数 (`shape`) | `bank.npy` SHA-256（实测 `VERIFIED`） | 仓库路径 |
|---|---:|---:|---:|---|---|
| `metal_nut` | 176 / 44 | `0.03125091` | 17,248 × 1024 | `ff083dbd229c9b6e503e2f01a84b5ff1e5eb36bb199fdd02be0072253b5947b8` | `app/artifacts/bc4-fourwindow/metal_nut/bank/bank.npy` |
| `screw` | 256 / 64 | `0.03125062` | 25,088 × 1024 | `47f66851a59b404ad3758cf30b9302552ecb718449a0df5eb7c585e502e41f6c` | `app/artifacts/bc4-fourwindow/screw/bank/bank.npy` |
| `cable` | 179 / 45 | `0.03128474` | 17,561 × 1024 | `c77a0d99c43240dd54c45fd379603c509430b5a9dd1e9d37327cf1e53ea49d89` | `app/artifacts/bc4-fourwindow/cable/bank/bank.npy` |
| `transistor` | 170 / 43 | `0.03132409` | 16,699 × 1024 | `2650203ffb6541276c7fe795673a192615bb516d6433f8c43cd11ac580eae65e` | `app/artifacts/bc4-fourwindow/transistor/bank/bank.npy` |
| `grid` | 211 / 53 | `0.03127947` | 20,697 × 1024 | `770038582ddf8f7c908dd362b9fed46d248e9dc10538ca0588c4d19763adc376` | `app/artifacts/bc4-fourwindow/grid/bank/bank.npy` |
| **合计** | **992 / 249** | **≈ 3.125%** | **97,293 × 1024** | — | 5/5 在库（当前交付） |

### 2.5 `M0'`（80% 留出法中心裁剪库 — 当前交付中心库，E1 / Exp10）

- **状态**：**交付中**（E1 已完成建库、249 张留出正常图阈值标定与交付切换；共享 `experiments/exp8_pb_bank_thresholds/split_lists.json`，SHA-256 `d452b55ce410583f...`）
- **构建机 / 精度**：本机 CPU (`Intel i5-1155G7`, 4 线程) / ONNX Runtime CPU 纯 `FP32`（`wide_resnet50_2_legacy_bn_l2l3.onnx`，Legacy-BN `v1_legacy_43_129_0`）
- **数据比例 / Seed**：`80% train/good` 建库（992 张 × 1 窗 = 777,728 候选 patch，等容量 `≈12.500%`）+ `20% train/good` 留出标定（249 张）/ `coreset_seed=0` (`use_backbone_rng_offset=True`), `split_seed=42`

| 类别 | 建库图数 (80%) / 标定图数 (20%) | 精确 `coreset_ratio` | 向量数 (`shape`) | `bank.npy` 字节数 | `bank.npy` SHA-256（实测 `VERIFIED`） | 仓库路径 |
|---|---:|---:|---:|---:|---|---|
| `metal_nut` | 176 / 44 | `0.12500362` | 17,248 × 1024 | 70,647,936 | `bc9834de992484166f79e1ccf3a70ff24f9fb1c8006bed2b8ab93e9d447b30c7` | `app/artifacts/m0prime-centre/metal_nut/bank/bank.npy` |
| `screw` | 256 / 64 | `0.12500249` | 25,088 × 1024 | 102,760,576 | `4f17a9d171602e45e9297150e339c64305b099a4656fda5a8cb435f2a3ceb4eb` | `app/artifacts/m0prime-centre/screw/bank/bank.npy` |
| `cable` | 179 / 45 | `0.12513895` | 17,561 × 1024 | 71,929,984 | `b3886b5af8e5dbbcf380dbd8e21110d9f7e382bccd45fe4956cd3fc97a1865e8` | `app/artifacts/m0prime-centre/cable/bank/bank.npy` |
| `transistor` | 170 / 43 | `0.12529637` | 16,699 × 1024 | 68,399,232 | `7abcc1f95487b2b271907727dfbe9cc0f8f32be98a3159fb73795bcf496e7988` | `app/artifacts/m0prime-centre/transistor/bank/bank.npy` |
| `grid` | 211 / 53 | `0.12511788` | 20,697 × 1024 | 84,775,040 | `78cdab590972b0eb0e86846b27a1088db86c07aa2c81c8f8484c036134b1635a` | `app/artifacts/m0prime-centre/grid/bank/bank.npy` |
| **合计** | **992 / 249** | **≈ 12.500%** | **97,293 × 1024** | **398,512,768** | — | 5/5 在库（当前交付） |
