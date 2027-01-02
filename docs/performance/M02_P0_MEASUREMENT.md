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

### 1.4 实测验证（T01/T02/T03，2027-01-02 07:18–07:55 第一个干净窗口）

`perf/m02/validate_metrics.py` 对每个会话要求 inputs == started == committed == metrics、metrics 事件携带本单元编号、无重复/缺失、说话单元带自己的 Token2Wav 计时（`perf/m02/evidence/p0/t-series-clean-window.json`）：

| 运行 | 每会话 inputs/started/committed/metrics | 结果 |
| --- | --- | --- |
| T01（原始 B0 二进制 + 当前客户端）001-backpack，3 会话 | 24/24/24/**23** | FAIL ×3：`missing ['u0000']`，23 条 metrics 标成上一单元 → 缺陷按预期复现 |
| T02 002-speed，4 会话（1 预热） | 19/19/19/19 | 3 PASS；1 会话 FAIL：1 个说话单元 Token2Wav 计时为空（§1.5） |
| T03 002-speed，4 会话（1 预热） | 19/19/19/19 | 4 PASS（0 映射错误） |
| T02 / T03 001-backpack，各 3 会话 | 24/24/24/24 | 全部 PASS |
| T02 / T03 plain duplex（chat），各 3 会话 | — | PASS |
| 工具双工（agent 模式每会话 3 次工具调用）、长会话（002×3）、同会话 agent↔chat 切换、重连（每会话新建连接） | `T02/T03-002x3-agent`、`-002-switch` 在计时链中 | 待补 |

计时修复不改性能：T01 vs T02（001-backpack，2 对会话，干净窗口）commit 均值 12 142 → 12 351 ms（比值 1.017，95% 上界 1.027），P50 比值 1.014（`evidence/p0/001-T01-vs-T02.json`）。002-speed 上的同一对比待 T01b 重跑（首个 T01b 被代理自身 UI 污染，§5）。

### 1.5 第二个归属缺陷：Token2Wav 计时只保留最后一个事件（功能运行 F-T02-002-agent，06:31）

- 现象：索引修复后 19/19/19/19 全部对齐，但单元 `u0014` 有 145 920 字节 `response.spoken.delta`，metrics 却是 `cost_token2wav_ms: null`、`non_spoken_steps: 25`（`evidence/metrics/t2w-attribution-finding.json`）。
- 机理：T2W 线程（`omni.cpp` `t2w_thread_func_o5`）每单元处理多个事件（每 3 个音频 token 一个，多数不产出音频：`[prof] t2w tok_in=3 audio=0.000s`），每个事件都调用 `unit_timing_cb`；`FcMetricsState::on_timing` 用最新值覆盖旧值，decode 线程 commit 时 `publish` 发出"最后一个事件"的值。因此 (a) 最后一个事件无音频 → 已说话的单元报 null；(b) commit 之后才完成的声码器时间被丢弃（`u0013` 的 96 000 字节 PCM 在其 commit 之后到达）。
- 修复 `perf/m02/patches/metrics-t2w.patch`（叠加在索引修复上）：`unit_timing_cb` 增加 `t2w_unit_done`（关闭该单元 T2W 流的 flush/final 事件）；`FcMetricsState` 按单元**累加**每个事件的声码器时间，`tts_prep/tts` 保留最后一个非负值，收到关闭事件且 decode 侧已 commit 才发布；已发布单元忽略迟到的回调；commit 后 2 s 仍未关闭按已累计值发布（兜底）；metrics 增加 `t2w_events`。构建用例 `m02-t02-t2w` / `m02-t03-t2w`；功能矩阵排在计时链之后。
- 不放宽校验：`validate_metrics.py` 的"说话单元必须有 Token2Wav 计时"规则保留，不用 null 当正常。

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
| `System`（pid 4）copy 引擎 ≤16.3% | 8060S copy | 引擎自身在 `GGML_HIP_NO_VMM` 下 27 GB 共享内存的内核侧拷贝，不是第三方 | 不计入外来负载（已在采样器中排除） |
| `ZCode.exe`（代理自身的桌面 UI）3D 9% + `dwm.exe` 3D 6.7–8.5% | 8060S 3D | 同适配器外来负载：4 个采样 ≥5%，峰值 15.7% → T01b-002-agent 判 INVALID | 代理在计时运行期间保持低输出；T01b 重跑。证据 `evidence/load/t01b-zcode-ui-contamination.json` |
| `OLED Care Screensaver.scr` 02:26–07:18（≈4 h） | 8060S 3D + ≈3 个 CPU 核 | 整个时段没有有效计时（慢 15–35%） | 新增 `run_bench.py --functional`：只回答正确性问题（映射、工具、切换），`result.json` 标 `functional_only`，`compare_results.py` 一律判 INVALID |

`collect_metrics.py` 现在默认每秒记录：引擎适配器、同适配器外来进程合计（`foreign_pct`，≥5% 判污染）、其他适配器合计（`other_adapter_pct`，≥20% 判污染）、每个外来进程的 pid/适配器/引擎/峰值/进程名；`run_bench.py` 把测前快照、测中记录、测后快照合成 `load.json` 并给出 `contaminated`。`compare_results.py` 对污染运行给 INVALID。

## 6. Mac 参照

见 [MAC_PARITY_AUDIT.md](MAC_PARITY_AUDIT.md)：原始数据 120/120 复算一致；模型权重字节一致；引擎提交差一天；`max_slice_nums` 2（Mac，203 视觉 token）vs 1（我们，64）；线程 4 vs 默认；无 seed。

## 7. 并发代理

两个代理（Windows Codex、ZCode）同时在同一工作树推进 M02.1。`run_bench.py` 持 `BENCH.lock` 并在检测到编译进程/他人引擎/他人基准时拒绝测量；`perf_ryzen.py build` 等 `BENCH.lock` 释放后持 `BUILD.lock`。2027-01-02 06:20 起增加 `CPU.lock`：Quark 量化、ONNX 导出、大校准这类不是编译器却吃满核心的任务用 `python perf/m02/locks.py CPU "<用途>" -- <命令>` 包起来，任何测量（含 `--functional`）都等它结束。规则与分工见 `perf/m02/LOCKS.md`。

## 8. 未完成 / 阻塞

- T01/T02/T03：002-agent、001-agent、chat 已在干净窗口完成（§1.4）；x3 长会话、switch、T01b 重跑与 Token2Wav 归属修复（§1.5）的功能矩阵仍在队列中。
- 归因构建（`m02-attrib-b0`、`m02-attrib-g01`）已构建（04:15）；`ATTRIB-*` 运行排在 T 链末尾。
- V06（进程内 ONNX 视觉塔）与 NPU 路线的两个纠正：引擎 tile 是 **28 行×36 列**（此前 36×28 的导出/校准/Quark 输入全部转置、作废重做）；HIP 设备预处理路径下 packed 图输入 `inp_raw` 计算后回读的不是像素，ORT 钩子与 V00 dump 改为从预处理输出取像素（`evidence/npu/v06-device-pixel-readback.json`）。导出器的 PyTorch 塔在真实 tile 上与引擎逐阶段一致（最终 cosine 0.998）。
- 10 对交替 A/B、25 对最终会话：T 链结束后按 `PRELIMINARY → AB_10 → FINAL` 推进；每对需 ~5 分钟 GPU，与 Codex 的 G02 测量串行。
- 屏保污染需要用户在测量期间关闭 OLED Care / 屏幕保护（代理不擅自停止用户程序）。
