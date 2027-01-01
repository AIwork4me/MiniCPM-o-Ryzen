# M02.1 · P0 测量体系修正报告

日期：2027-01-02。任务书：MISSION M02.1 §三～§七（外部审阅发现的测量体系问题）。本报告只记录**已实测/已源码证实**的事实；未验证项明确标注。

## 1. FC 单元计时归属缺陷（PR #9 的最小移植）

### 1.1 机理（源码，引擎 de250a94）

- `tools/server/ws_handler.cpp:2366` 对每个 `input.append` 调用 `stream_prefill(...)`；在异步双工路径上它进入 `duplex_prefill()`（`tools/omni/omni.cpp:14605`），**只把请求推入 `encoder_queue` 就返回**。
- `octx->fc_unit_index` 由 LLM 线程在融合预填充完成时才 `+= 1`（`omni.cpp:12850`，`duplex_do_prefill_fused`）。
- 原 `ws_handler.cpp:2374` 在 `stream_prefill` 返回后**立即**读取 `fc_unit_index` → 拿到的是上一单元的编号（首单元为 −1，`omni.cpp:2466` 初始化）。
- `FcMetricsState::publish(unit_index, event)` / `on_timing(unit_index, ...)`（`ws_handler.cpp:1321-1396`）都按这个编号拼接 TTS/Token2Wav 计时：handler 用 N−1 发布，T2W 回调用 N → 上一单元的计时被拼进下一单元的 metrics；首条事件永远卡在 −1；末单元的 TTS 计时永远等不到配对。

### 1.2 与观测完全吻合

19 个输入 → 19 started、19 committed、**18** metrics、**18** issues（`validate_metrics.py` 在 B0-002-agent 与 G01-002-agent 的 8 个会话上全部复现：`metrics input ids differ: missing ['u0000']`，`18 metrics events carry another unit's index`，事件样例 `[7299, 'response.unit.metrics', 0, 'u0001']` 即单元 1 的 metrics 被标成 0）。这正是审阅者给出的 19/19/18/18。

### 1.3 修复

`perf/m02/patches/metrics-index.patch`（PR #9 `fc-metrics-index.patch` 原样移植，18 行，上下文在 de250a94+compat 上完全一致）：把 `const int fc_unit_index = octx->fc_unit_index;` 移到 `stream_decode` 与 `stream_decode_non_spoken` 都成功之后、生成 metrics 之前。此时本单元预填充已由 LLM 线程完成（编号已递增），而本 handler 尚未提交下一单元（读循环串行），**不存在竞争**；不加设备同步，不做固定加一。构建用例：`m02-t02`（B0-fixed + 修复）、`m02-t03`（G01 + 修复），组合补丁 `apm-fix+metrics.patch` / `apm-fix+g01+metrics.patch` 由独立补丁逐字节拼接（`tests/test_perf.py::test_metrics_fix_is_the_same_edit_in_every_fixed_case`）。

### 1.4 实测验证（T01/T02/T03）

见 §4 结果表（由 `perf/m02/validate_metrics.py` 生成，`perf/m02/evidence/metrics/`）。

## 2. 引擎 `[prof]` 时间线的真实含义（审阅者怀疑点的证实）

引擎日志的 `[prof] llm prefill (fused) … ms=` 只是 **主机入队时间**：HIP 提交是异步的，预填充 kernel 在队列里继续执行，直到下一段需要读取 logits 的 decode 才被迫同步。因此 **预填充的真实 GPU 时间被记在了 `llm decode (fc spoken)` 段**（3 个 token 不可能花 1.1–1.6 s）。各构建 57 单元的中位数（`[prof]` 行解析）：

| 构建 | VPM | APM（与 VPM 并行） | prefill（主机侧） | spoken "3 token" | non-spoken | G01 相对 B0 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 | 341 ms | 235 ms | 14.5 ms | **1535 ms** | 509 ms | — |
| G01 | 306 ms | 204 ms | 17.6 ms | **1122 ms** | 275 ms | 预填充少 ≈400 ms/单元（≈ −31%） |
| G04a | 346 ms | 250 ms | 16.5 ms | 1595 ms | 366 ms | 无收益 |
| G01+G04a | 329 ms | 240 ms | 14.8 ms | 1166 ms | 286 ms | 比 G01 单独更慢 |

- 稳态 decode ≈ 3 token × 85 ms ≈ 255 ms，所以 spoken 段里 B0 ≈1.28 s、G01 ≈0.87 s 是预填充的 MoE 计算。
- 归因构建（`m02-attrib-b0` / `m02-attrib-g01`，`OMNI_ATTRIB_SYNC=1`）在三段边界做 `llama_synchronize`，让每段 `[prof]` 只含自己的 GPU 时间；正式性能构建不含任何同步。

## 3. G01 的 kernel 原理（修正 "81 token → mmq_x=88" 的说法）

`mul_mat_id` 的 `mmq_args`：`ncols_max = ne12`（token 数，融合预填充 81）、`ncols_dst = ne12 × n_expert_used`（token×top-k 槽位）、`nchannels_y = ne02`（专家数）。tile 搜索循环 `mmq_x = 8,16,…,128`，gfx1151 走 WMMA：`mmq_get_granularity_host` 在 `mmq_x<128` 时为 16、`≥128` 为 32，候选只可能是 16,32,…,112,128；**88 被 `88 % 16 != 0` 跳过，从来不是 tile 宽度**。

- B0：`ntiles_x = ceil(ncols_max / mmq_x)`，81 token → mmq_x=96 时才降到 1 → tile **96**。
- G01（AMD PR 39）：`ncols_to_tile = min(2·ceil(ncols_dst/nchannels_y), ncols_max)`，即按"每专家平均 token 数的两倍"选 tile → 对 81 token 选出更窄的 tile（典型 **32**）；网格 x 维 `ntx = ceil(ncols_max/mmq_x)` 从 1 变 3。每个 (专家, tile) block 只处理落在该 tile 列范围内的该专家 token：更窄的 tile 让每个非空 block 浪费的通道更少，空 block 更多但立即退出。
- G04a（AMD PR 25）：只把 RDNA3.5 的 `mmq_y` 128→64（nwarps 本来就是 4），单独与叠加都无收益 → 否决。
- 实际命中的矩阵、每个矩阵的分派（mmq_x_best、网格、LDS、专家 token 直方图、有效/空 block）由归因构建的 `GGML_CUDA_MMQ_TRACE` 逐次记录（`perf/m02/patches/mmq-trace.patch`），结果见 `evidence/gpu/mmq-dispatch-*`。

## 4. 统计与账本

- **分位数**：正式口径 = 线性插值（numpy 默认，R type 7，与 Mac 参考仓一致）。此前存在三种 nearest-rank 变体（Python `round(q·(n−1))`、JS 客户端 `ceil(q·n)−1`、……），同一组 `[0,1,2,9]` 的 P50 分别给 2 与 1。旧结果保留原口径并打标（`legacy.quantile`），JS 客户端 summary 保留旧字段并新增 `p50_linear/p95_linear`。
- **配对统计**：`analyze.paired_bootstrap` 以会话对为重采样单位，对 Mean、P50、P95 **分别**给出比值与单侧 95% 上界；不把均值的上界当作 P95 的证据（单测 `test_paired_bootstrap_resamples_sessions_and_keeps_statistics_apart` 构造了"均值更快、P95 更慢"的反例）。
- **配对合同**（`perf/m02/pairing.py`）：fixture 哈希、输入 ID 顺序、场景、模式、参考声音、客户端代码哈希、引擎命令行、环境开关、`session_config`、模型哈希必须一致；会话数不等或有失败会话 → 拒绝配对（不截断、不静默过滤）。
- **可信度分级**：`PRELIMINARY`（<10 会话对）/ `AB_10`（≥10 对）/ `FINAL`（≥25 对）/ `INVALID`（合同不成立、失败会话或负载污染）。此前所有 A/B（B0 vs G01、B0 vs G04a、G01 vs G01+G04a）均为 PRELIMINARY。
- **账本**：`ledger.py regenerate` 从原始 run 目录重建（旧版留 `experiments.v1.jsonl`，旧数字留 `legacy`）。B0-002-agent 的 generate_ms/wall_clock_ms n=0 → 54（追加该记录时 `unit_values` 尚无 metrics 嵌套回退）。B0 复算：5 轮冷启动、16 会话（5 预热、10 正式、1 切换）、30/30 有效回执（正式会话 19）。详见 `perf/m02/LEDGER_CHANGES.md`。
- **合同发现**：B0-002-agent 用的 `bench.mjs` 哈希 `4f59eccd…` 与其后所有运行（`19aaa078…`）不同（未提交的中间版本）→ 以它为基线的配对在严格合同下不成立，T01 用原始 B0 二进制 + 当前客户端重跑作为严格基线。

## 5. 测量污染

| 来源 | 适配器 / 引擎 | 判定 | 处理 |
| --- | --- | --- | --- |
| PID 19384 `WorkloadsSessionHost.exe`（Windows 工作负载管理器）43–58% | **NPU**（LUID `0x138e4`，仅 compute 引擎；用持续 VitisAI 负载把进程钉到该 LUID 上确认）| 不占 8060S compute；共享 LPDDR5X 带宽与 SoC 功耗 → 低等级污染。只出现在 B0-002-chat/switch、B0-001-chat 测前快照 | 保留结果并标记；证据 `evidence/npu/adapter-luid-mapping.json` |
| `OLED Care Screensaver.scr`（华硕 OLED 屏保，空闲触发）峰值 12.7% | **8060S 3D 引擎** | 同适配器外来负载 → 受影响时段按规则 INVALID（T01 的最后一个会话） | 不停止用户程序；每轮 `load.json` 按适配器记录；建议正式测量期间关闭屏保/OLED Care |
| `System`（pid 4）copy 引擎 ≤10.9% | 8060S copy | 引擎自身在 `GGML_HIP_NO_VMM` 下 52 GB 共享内存的内核侧拷贝，不是第三方 | 不计入外来负载（已在采样器中排除） |

`collect_metrics.py` 现在默认每秒记录：引擎适配器、同适配器外来进程合计（`foreign_pct`，≥5% 判污染）、其他适配器合计（`other_adapter_pct`，≥20% 判污染）、每个外来进程的 pid/适配器/引擎/峰值/进程名；`run_bench.py` 把测前快照、测中记录、测后快照合成 `load.json` 并给出 `contaminated`。`compare_results.py` 对污染运行给 INVALID。

## 6. Mac 参照

见 [MAC_PARITY_AUDIT.md](MAC_PARITY_AUDIT.md)：原始数据 120/120 复算一致；模型权重字节一致；引擎提交差一天；`max_slice_nums` 2（Mac，203 视觉 token）vs 1（我们，64）；线程 4 vs 默认；无 seed。

## 7. 并发代理

两个代理（Windows Codex、ZCode）同时在同一工作树推进 M02.1。`run_bench.py` 持 `BENCH.lock` 并在检测到编译进程/他人引擎/他人基准时拒绝测量；`perf_ryzen.py build` 等 `BENCH.lock` 释放后持 `BUILD.lock`。规则与分工见 `perf/m02/LOCKS.md`。

## 8. 未完成 / 阻塞

- T01/T02/T03 的完整验证矩阵与性能等价比较：运行中（本文件 §1.4 与 §9 随链结束补齐）。
- 归因构建（`m02-attrib-b0`、`m02-attrib-g01`）尚未构建：待 T 链让出 CPU 后排队。
- 10 对交替 A/B、25 对最终会话：T 链结束后按 `PRELIMINARY → AB_10 → FINAL` 推进；每对需 ~5 分钟 GPU，与 Codex 的 G02 测量串行。
- 屏保污染需要用户在测量期间关闭 OLED Care / 屏幕保护（代理不擅自停止用户程序）。
