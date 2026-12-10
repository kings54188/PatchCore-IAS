# E9 并发复测实验报告（P-D 协议后续小项）

- **执行时间窗口**：`2026-12-08T09:47:25+08:00` – `2026-12-08T09:48:41+08:00`（总墙钟 `76.641 s`）
- **Git 基线**：`c0dc5208cbc1cacc80409d743bcfd6a01da04a3a`（未修改 app 代码、测试、交付库与论文）
- **测试对象**：交付库四窗口模式 `four_window_agg2`（`Bc(4)'`，80% train/good seed=42，Agg-2 `K=256`，`PATCHCORE_BACKEND=onnx`，阈值来源 `app/system/reference_thresholds.json`）
- **所用数据集**：仅使用 `splits/dev_182.json`（开发集 3 类共 6 张图），**未触碰 `splits/holdout_421.json`**
- **核心结论（仅限实测 2 并发）**：
  1. **可用性与正确性**：4 组 × 3 轮共 **24 次双并发 `POST /api/detect` 请求全部返回 HTTP 200**，零超时、零异常；所有并发响应分数与同服务单请求 HTTP 基线逐图完全一致（`max_abs_diff = 0.0`），且与 exp10 离线/函数级 `dev182_per_image_scores.csv` 逐图完全一致（`max_abs_diff = 0.0`）；判定标签（`normal`/`review`）与 `bank_sha256` 24/24 全部一致。
  2. **并发排队行为**：未修改服务端 [app.py](file:///home/k/projects/patchcore-thesis/app/system/app.py) 通过 `ThreadPoolExecutor(max_workers=1)` 串行化模型与 FAISS 推理（避免 `state.predictor` 竞态）。在 2 并发同时到达时，先进入执行器的请求耗时约 **1× 单请求**（均值 `1984.594 ms`，区间 `1713.045–2453.701 ms`），排队等待的第二个请求端到端耗时约 **2× 单请求**（均值 `4007.485 ms`，区间 `3423.421–4627.591 ms`），跨类切库并发（`grid` + `screw`）因触发 `state.predictor` 切换额外引入约 `260–310 ms` 切库开销。
  3. **健康接口与日志**：同步 `GET /api/health` 独立于推理单线程执行器。启动初始 1 次、并发进行期间 12 次（12/12 实测确认双检测请求均处于在途状态）、轮后 12 次及结束 1 次共 **26 次健康探测全部返回 HTTP 200 与完整正常响应体**；并发中健康响应耗时均值 `6.402 ms`（`5.054–14.302 ms`），轮后均值 `7.185 ms`（`4.490–34.465 ms`）。服务端日志 [server.log](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/server.log) 共 72 行，**零 `ERROR` / `WARNING` / `Traceback` / 非 200 响应**；SQLite WAL 历史表实测落库 `37/37` 条（3 次类别预热 + 6 次单请求基线 + 4 次组预热 + 24 次并发检测），零锁冲突。
  4. **内存实测观察（如实记录）**：服务端进程 `VmHWM / VmRSS` 从空载 `80.42 / 80.42 MiB` 升至单请求基线后 `1229.87 / 1132.57 MiB`，在多轮切换及并发结束后升至 `2466.30 / 2369.08 MiB`（占本机 `14.902 GiB` 内存约 `16.2%`，无 OOM 或报错，但在单进程反复重载跨类库时 glibc/ORT/FAISS 驻留内存明显高于单类稳态）。
  5. **结论边界**：本实验仅实测 **2 并发**，不推断更高并发度（如 4/8/16 并发）下的排队超时或内存表现。

---

## 1. 接口核对与测试方法

### 1.1 服务端接口核对（[app/system/app.py](file:///home/k/projects/patchcore-thesis/app/system/app.py)）
- **健康接口**：`GET /api/health`（同步函数，运行于 AnyIO 默认线程池，不被 `app.state.executor` 阻塞），正常返回 HTTP 200 与 JSON：
  ```json
  {"status": "ok", "device": "cpu", "backend": "onnx", "available_backends": ["onnx", "pytorch"]}
  ```
- **检测接口**：`POST /api/detect`（异步路由，内部经 `run_in_executor(state.executor, run_detection, ...)` 派发至 `ThreadPoolExecutor(max_workers=1)`，SQLite 开启 `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;`）。
- **服务启动与调用口径（与 E7 [bench_http_e2e.py](file:///home/k/projects/patchcore-thesis/experiments/exp12_e7_perf/bench_http_e2e.py) 一致）**：
  - 未修改 `uvicorn system.app:app --host 127.0.0.1 --port <free_port> --log-level info`
  - 环境变量：`PATCHCORE_BACKEND=onnx`、`PATCHCORE_DATA_DIR=/tmp/e9_concurrency_srv_*`（独立临时目录，测试后安全清理）、`CUDA_VISIBLE_DEVICES=""`、`PYTHONPATH=app/src:app`
  - 请求体：`data={"category": cat, "mode": "four_window_agg2", "use_threshold": "true", "threshold_mode": "reference"}`，`files={"image": (filename, png_bytes, "image/png")}`

### 1.2 并发方式、分组与所用图像
- **硬件与电源环境**：`11th Gen Intel(R) Core(TM) i5-1155G7 @ 2.50GHz`（4C/8T），AC 电源在线（`ac_online=1`，`governor=powersave`，`EPP=performance`，起始 `loadavg=[0.103, 0.569, 0.940]`）。
- **样本选取**：从 `splits/dev_182.json` 按路径排序各取第 1 张正常图与第 1 张异常图，覆盖 3 个类别（含推荐四窗口类 `grid`、目标类 `metal_nut` 及最大特征库类 `screw` 25,088 向量）：
  - `grid`：`test/good/008.png`（label=0）、`test/bent/002.png`（label=1）
  - `metal_nut`：`test/good/000.png`（label=0）、`test/bent/005.png`（label=1）
  - `screw`：`test/good/003.png`（label=0）、`test/manipulated_front/000.png`（label=1）
- **执行流程**：
  1. 初始 `GET /api/health` 确认服务就绪。
  2. **单请求 HTTP 基线**：每类先预热 1 次，再逐图串行发送 `POST /api/detect`，记录单请求分数、阈值、判定结果与耗时，并与 `experiments/exp10_m0prime_e1e2/dev182_per_image_scores.csv` 核对。
  3. **2 并发复测（4 组 × 3 轮 = 12 轮，共 24 次并发检测）**：
     - `same_cat_grid`（同类别稳态）：`grid/test/good/008.png` + `grid/test/bent/002.png`
     - `same_cat_metal_nut`（同类别稳态）：`metal_nut/test/good/000.png` + `metal_nut/test/bent/005.png`
     - `same_cat_screw`（同类别稳态）：`screw/test/good/003.png` + `screw/test/manipulated_front/000.png`
     - `cross_cat_grid_screw`（跨类别切库并发）：`grid/test/bent/002.png` + `screw/test/manipulated_front/000.png`
     - 每轮在同一 Python 进程内用 `ThreadPoolExecutor(max_workers=2)` 创建两个工作线程（各自独立 `httpx.Client`），通过 `threading.Barrier(2)` 同步释放后同时发出 `POST /api/detect`。
     - 同步释放 `350 ms` 后，主线程向 `GET /api/health` 发出并发期间健康探测，并通过单调时钟验证 `t_req_start <= t_health_start < t_health_end < min(t_req0_end, t_req1_end)`（双检测请求均在途）；两请求全部返回后再调一次 `GET /api/health`。
  4. 所有轮次结束后执行最终 `GET /api/health` 与 `GET /api/history?limit=100` 核查，终止服务并审计 `server.log`。

---

## 2. 单请求 HTTP 基线（`splits/dev_182.json`，`four_window_agg2`）

| 类别 | 图像 | 标签 | HTTP | 单请求分数 | 阈值 `t_p95` | 判定 | vs exp10 差值 | HTTP E2E (ms) | 服务端推理 (ms) | `bank_sha256` 前16位 |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `grid` | `test/good/008.png` | 0 | 200 | 1.361375 | 1.461996 | `normal` | `0.0` | 1588.031 | 1398.660 | `770038582ddf8f7c` |
| `grid` | `test/bent/002.png` | 1 | 200 | 2.947805 | 1.461996 | `review` | `0.0` | 1578.368 | 1394.887 | `770038582ddf8f7c` |
| `metal_nut` | `test/good/000.png` | 0 | 200 | 2.159854 | 2.689123 | `normal` | `0.0` | 1704.771 | 1523.178 | `ff083dbd229c9b6e` |
| `metal_nut` | `test/bent/005.png` | 1 | 200 | 5.716711 | 2.689123 | `review` | `0.0` | 1702.725 | 1520.787 | `ff083dbd229c9b6e` |
| `screw` | `test/good/003.png` | 0 | 200 | 1.321566 | 1.439637 | `normal` | `0.0` | 2123.391 | 1934.829 | `47f66851a59b404a` |
| `screw` | `test/manipulated_front/000.png` | 1 | 200 | 2.029266 | 1.439637 | `review` | `0.0` | 2121.896 | 1935.288 | `47f66851a59b404a` |

---

## 3. 逐轮并发结果表（4 组 × 3 轮 = 12 轮）

全部 24 次并发请求与单请求基线（以及 exp10 CSV）的分数绝对差均为 `0.0`，判定结果与 `bank_sha256` 100% 一致；全部 12 次并发中健康探测均经时间戳确认为双请求在途（`both_in_flight=True`）。

| 组别 | 轮次 | 请求0（类/图） | 请求0 状态 / 分数 / HTTP(ms) / 推理(ms) | 请求1（类/图） | 请求1 状态 / 分数 / HTTP(ms) / 推理(ms) | 轮次墙钟 (ms) | `max_abs_diff` | 并发中 `/api/health` | 轮后 `/api/health` |
|---|---:|---|---|---|---|---:|---:|---|---|
| `same_cat_grid` | 1 | `grid` `good/008` | `200` / `1.361375` / `3793.1` / `1706.2` | `grid` `bent/002` | `200` / `2.947805` / `1901.1` / `1715.5` | 3793.4 | `0.0` | `200` / `5.24 ms` (在途) | `200` / `4.71 ms` |
| `same_cat_grid` | 2 | `grid` `good/008` | `200` / `1.361375` / `1895.6` / `1706.0` | `grid` `bent/002` | `200` / `2.947805` / `3784.1` / `1707.0` | 3784.4 | `0.0` | `200` / `14.30 ms` (在途) | `200` / `34.46 ms` |
| `same_cat_grid` | 3 | `grid` `good/008` | `200` / `1.361375` / `1899.9` / `1709.9` | `grid` `bent/002` | `200` / `2.947805` / `3791.0` / `1708.9` | 3791.3 | `0.0` | `200` / `5.30 ms` (在途) | `200` / `4.83 ms` |
| `same_cat_metal_nut` | 1 | `metal_nut` `good/000` | `200` / `2.159854` / `1713.0` / `1530.3` | `metal_nut` `bent/005` | `200` / `5.716711` / `3423.4` / `1531.2` | 3423.4 | `0.0` | `200` / `5.23 ms` (在途) | `200` / `4.88 ms` |
| `same_cat_metal_nut` | 2 | `metal_nut` `good/000` | `200` / `2.159854` / `3425.8` / `1532.6` | `metal_nut` `bent/005` | `200` / `5.716711` / `1719.7` / `1531.2` | 3431.6 | `0.0` | `200` / `5.46 ms` (在途) | `200` / `4.67 ms` |
| `same_cat_metal_nut` | 3 | `metal_nut` `good/000` | `200` / `2.159854` / `3432.5` / `1536.2` | `metal_nut` `bent/005` | `200` / `5.716711` / `1716.9` / `1533.6` | 3432.7 | `0.0` | `200` / `5.28 ms` (在途) | `200` / `4.67 ms` |
| `same_cat_screw` | 1 | `screw` `good/003` | `200` / `1.321566` / `4274.2` / `1952.7` | `screw` `m_front/000` | `200` / `2.029266` / `2138.6` / `1951.2` | 4274.4 | `0.0` | `200` / `5.05 ms` (在途) | `200` / `4.49 ms` |
| `same_cat_screw` | 2 | `screw` `good/003` | `200` / `1.321566` / `4280.4` / `1951.5` | `screw` `m_front/000` | `200` / `2.029266` / `2146.2` / `1953.3` | 4280.6 | `0.0` | `200` / `5.25 ms` (在途) | `200` / `4.86 ms` |
| `same_cat_screw` | 3 | `screw` `good/003` | `200` / `1.321566` / `4279.5` / `1953.0` | `screw` `m_front/000` | `200` / `2.029266` / `2143.6` / `1956.2` | 4279.7 | `0.0` | `200` / `5.23 ms` (在途) | `200` / `4.68 ms` |
| `cross_cat_grid_screw` | 1 | `grid` `bent/002` | `200` / `2.947805` / `4622.5` / `1716.1` | `screw` `m_front/000` | `200` / `2.029266` / `2453.7` / `1953.3` | 4622.6 | `0.0` | `200` / `7.68 ms` (在途) | `200` / `4.59 ms` |
| `cross_cat_grid_screw` | 2 | `grid` `bent/002` | `200` / `2.947805` / `1908.2` / `1717.1` | `screw` `m_front/000` | `200` / `2.029266` / `4355.6` / `1954.3` | 4355.7 | `0.0` | `200` / `5.29 ms` (在途) | `200` / `4.66 ms` |
| `cross_cat_grid_screw` | 3 | `grid` `bent/002` | `200` / `2.947805` / `2178.8` / `1721.5` | `screw` `m_front/000` | `200` / `2.029266` / `4627.6` / `1954.4` | 4627.6 | `0.0` | `200` / `7.53 ms` (在途) | `200` / `4.72 ms` |

> 注：表中 `m_front/000` 为 `test/manipulated_front/000.png` 缩写；完整高精度逐请求记录见 [per_request_records.csv](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/per_request_records.csv)，逐轮与健康探测记录见 [per_round_health.csv](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/per_round_health.csv)。

---

## 4. 分组汇总、健康检查与服务端日志审计

### 4.1 分组耗时汇总（ms）

| 组别 | 类型 | 200 成功率 | `max_abs_diff` | 先完成 HTTP 均值 (min–max) | 后完成 HTTP 均值 (min–max) | 服务端推理均值 | 并发中健康均值 | 轮后健康均值 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `same_cat_grid` | 同类稳态 | 6/6 | `0.0` | 1898.8 (1895.6–1901.1) | 3789.4 (3784.1–3793.1) | 1708.9 | 8.28 | 14.67 |
| `same_cat_metal_nut` | 同类稳态 | 6/6 | `0.0` | 1716.5 (1713.0–1719.7) | 3427.2 (3423.4–3432.5) | 1532.5 | 5.32 | 4.74 |
| `same_cat_screw` | 同类稳态 | 6/6 | `0.0` | 2142.8 (2138.6–2146.2) | 4278.0 (4274.2–4280.4) | 1953.0 | 5.18 | 4.68 |
| `cross_cat_grid_screw` | 跨类切库 | 6/6 | `0.0` | 2180.2 (1908.2–2453.7) | 4535.2 (4355.6–4627.6) | 1836.1 | 6.83 | 4.66 |
| **全体 12 轮汇总** | **2 并发** | **24/24** | **`0.0`** | **1984.6 (1713.0–2453.7)** | **4007.5 (3423.4–4627.6)** | **1757.6** | **6.40** | **7.19** |

- **关于 `grid` 单请求基线与并发中推理耗时差异的如实记录**：`grid` 单请求基线实测服务端推理约 `1394.9–1398.7 ms`，而后续 `same_cat_grid` 轮次实测服务端推理约 `1706.0–1715.5 ms`（`+310 ms`），`metal_nut`（`1520.8–1523.2` vs `1530.3–1536.2 ms`）与 `screw`（`1934.8–1935.3` vs `1951.2–1956.2 ms`）基本持平。本轮 `grid` 基线在服务冷启后最初 3 秒内（CPU 满频 4300 MHz）测得，随后热态下持续负载存在频率回落（结束遥测均值 1001.7 MHz）；分数一致性未受任何影响（`max_abs_diff = 0.0`）。

### 4.2 健康检查、日志与落库审计
- **健康检查**：初始探测 `200 / 31.021 ms`，并发中 12 次 `200 / 5.054–14.302 ms`（全部经时间戳确认在双检测请求在途期间完成），轮后 12 次 `200 / 4.490–34.465 ms`，结束探测 `200 / 4.845 ms`；26/26 响应体字段 `status="ok"`, `device="cpu"`, `backend="onnx"`, `available_backends=["onnx","pytorch"]` 全部正常。
- **服务端日志**：[server.log](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/server.log) 共 72 行，扫描 `ERROR` / `CRITICAL` / `WARNING` / `Traceback` / `Exception` 与 `500/503/422/415/413/404` 响应码均为 **0 条**；从访问日志顺序亦可直接观察到每轮 `GET /api/health 200 OK` 在两个 `POST /api/detect 200 OK` 完成前返回。
- **SQLite 落库校验**：`GET /api/history?limit=100` 返回 `37/37` 条记录（3 类别预热 + 6 单请求基线 + 4 组预热 + 24 并发检测），无漏记或锁超时。
- **进程内存快照**：`idle` `VmHWM/VmRSS = 80.42 / 80.42 MiB` → `after_baseline` `1229.87 / 1132.57 MiB` → `after_concurrency` `2466.30 / 2369.08 MiB`。

---

## 5. 冻结资产零改动核对

动手前记录 [frozen_assets_before.json](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/frozen_assets_before.json)（与 E7 结束快照 `0` 差异），结束后核对 [frozen_assets_after.json](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/frozen_assets_after.json)：

| 资产组 | 文件数 | 核对结果 | 关键 SHA-256（前 16 位 / 全值摘录） |
|---|---:|---|---|
| `app/system/reference_thresholds.json` | 1 | **PASS（零改动）** | `2b4947b1f59ccebf1f45524316e37c13d747358ee84bcf4c1ac39a2ee18fd4ab` |
| `results/final/banks_config.json` | 1 | **PASS（零改动）** | `754677b8f5fd5dfaad987a93ec8063da0754155349316cbea7c0b25eba991cf2` |
| 交付中心库 `app/artifacts/m0prime-centre/**` | 15 | **PASS（零改动）** | `bc9834de99248416` / `4f17a9d171602e45` / `b3886b5af8e5dbbc` / `7abcc1f95487b2b2` / `78cdab590972b0eb` |
| 交付四窗口库 `app/artifacts/bc4-fourwindow/**` | 15 | **PASS（零改动）** | `ff083dbd229c9b6e` / `47f66851a59b404a` / `c77a0d99c43240dd` / `2650203ffb654127` / `770038582ddf8f7c` |
| 归档原库 `M0`（15 文件） | 15 | **PASS（零改动）** | 15/15 字节一致 |
| App 代码/测试/ONNX 守卫文件 | 4 | **PASS（零改动）** | `system_inference.py`, `app.py`, `test_v2_closed_loop.py`, `wide_resnet50_2_legacy_bn_l2l3.onnx` |
| **合计** | **47 + 4** | **100% 零改动** | `changed_files=[]`, `changed_app_guard_files=[]` |

---

## 6. 产出文件与复现方法

- **脚本**：[bench_concurrency.py](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/bench_concurrency.py)
- **数据与日志**：
  - [per_request_records.csv](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/per_request_records.csv)（6 条单请求基线 + 24 条并发逐请求记录）
  - [per_round_health.csv](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/per_round_health.csv)（12 轮并发汇总与健康检查实测记录）
  - [summary.json](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/summary.json)（完整结构化统计与遥测）
  - [server.log](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/server.log)（完整 uvicorn 访问与生命周期日志）
  - [frozen_assets_before.json](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/frozen_assets_before.json) / [frozen_assets_after.json](file:///home/k/projects/patchcore-thesis/experiments/exp14_e9_concurrency/frozen_assets_after.json)
- **复现命令**（在仓库根目录执行）：
  ```bash
  .venv-cpu/bin/python experiments/exp14_e9_concurrency/bench_concurrency.py
  ```
