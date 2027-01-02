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

## 9. M02.2 · P0 定版与判定修正（2027-01-02 13:00 起）

任务书 M02.2 §3 要求把五项影响本轮判断的缺陷修掉、固定统一测量版，再进入 GPU 实验。证据：`perf/m02/evidence/p0/run-metadata-audit.json`、`002-T02v2-vs-T03v2.json`、`001-T02v2-vs-T03v2.json`、`perf/m02/evidence/gpu/GRAPH-AB-t03v2-002-agent.json`、`perf/m02/evidence/decode/per-unit-join-*.json`、`S-T03v2-002-validate.json`。

### 9.1 配对校验（`pairing.py`）

- 0300721 的 `model_sha256` 检查嵌在 `if variable_toggle:` 与 `if len({...}) < 2:` 两个条件里：只改模型哈希、`interval_ms` 或 `slices`，其他元数据相同，`pair_runs` 仍返回 ok。已移出，三类反例各一（`tests/test_m02.py::Pairing::test_three_counterexamples_that_used_to_pass`）。
- 合同新增 `interval_ms`、`slices`、`vendor_env`、`runtime_digest`（exe 旁与实际加载的 HIP 运行库哈希，不含 exe 本身）与逐会话 `init_digest`（客户端 `session.init` 载荷摘要，音频字节以 sha256 代替）。单开关实验（`--variable-toggle`）**必须同二进制**，变量键同时从 `toggles` 与 `vendor_env` 中豁免。计划会话数（`identity.sessions`）与实际完成数不一致即拒绝。缺 `model_sha256` 的历史记录保留并在 `downgraded` 中列出，证据封顶 PRELIMINARY。
- 调度：此前只要两个 run 目录起始时间交错就标 "alternating"，一个 A 进程跑三会话再一个 B 进程跑三会话也被标成交替。现在这种情况标 **blocked**；AB_10 / FINAL 需要每侧 ≥2 个进程且起始时间交错，否则封顶 PRELIMINARY。**M02.1 的全部 T 系列对比都是 blocked，不是交替实验。**
- 34 个 run 的逐项核对（`run-metadata-audit.json`）：早期 B0/G01/G04a 无模型哈希；三个早期 run 暂存的 HIP 运行库摘要与其余不同（`733a1779…` vs `0bde17b8…`），不能与 T 系列配对；T01b 重跑用的客户端 `3c9fe9ad…` 与 T02/T03 的 `4d18d2e3…` 不同，合同不成立，需重跑。

### 9.2 统一判定（`compare_results.py::run_verdict`、`run_bench.py`）

- `run_bench.py` 先写 `load.json` 再取 `gpu_busy_after`，所以 load.json 的"后"快照一直为空；测前快照在等待干净窗口**之前**抓取，会过期。现在测前快照在窗口干净 20 s 之后、取锁之前重抓；引擎退出后取"后"快照再写 `load.json`；三相位任一缺失或计数器读不到（`gpu_busy()` 返回 None）即 `monitoring_complete=false` → INVALID；构建重叠（`load_during_build`）也计入。
- `run_verdict` 把 `validate_metrics.py` 的结果、会话完成度、计划样本数、负载、构建重叠、`functional_only` 合成一个判定；任一项不过即 INVALID。`compare_results.py` 按**结构化结论**退出：0 = 有效（任一等级），2 = 合同不成立（无 `--force` 不写报告），3 = INVALID（报告已写）。此前输出 INVALID 时仍返回 0。
- 对历史 run 的结论：`T02-002-agent` 的 `validate_metrics` 不过（u0014 无声码器计时），所以 M02.1 的 002 T02-vs-T03 "−25%" 在统一判定下为 INVALID（仅对 commit/start 等外部事件有效）；全部 B0/G01/G04a 运行因索引缺陷 INVALID；`F-T02-002` 因 `functional_only` INVALID。这是如实降级，不是为了过而放宽。

### 9.3 Token2Wav 归属 v2（`metrics-v2.patch`，取代 `metrics-t2w.patch`）

核实 `chunk_end` 语义：Talker 对每个单元的最后一个 T2W 事件固定 `is_final=end_of_turn, is_chunk_end=!end_of_turn`（`omni.cpp` 推送点），中间流式事件 `chunk_end=false`，所以 `is_chunk_end || is_final` **每单元恰好触发一次**，就是单元结束。v1 补丁的真实缺陷与修正：

| 缺陷 | v2 |
|---|---|
| 2 s 兜底扫描只在下一次 `publish()`（下一单元 commit）触发，末单元永不超时 | 扫描在每次 publish、每次声码器回调和一个 500 ms 看门狗线程里运行 |
| 只有 `on_timing` 路径写 `t2w_events`，兜底与 256 溢出路径不发计时也不打标 | 所有发布走同一路径 `release_locked(reason)`，事件总带 `t2w_events`、`t2w_complete`、`t2w_release`（close / timeout / overflow / interrupt） |
| 打断路径清空 T2W 队列且回调从不触发 | 清队前收集 unit_index，解锁后以哨兵（`token2wav_ms=-1`）关闭，发布为 `interrupt` |
| 没有声码器事件的单元被报成 `cost_token2wav_ms=0.0`（补零冒充完整） | 无事件保持 null 并列入 `missing`；超时残缺保留部分和且 `t2w_complete=false` |
| 空单元 flush 的调用耗时不计 | `success ? t2w_ms : 0` |

### 9.4 逐单元阶段计时与队列深度（同一补丁）

此前每个 metrics 事件的 `prefill_ms`、`cost_llm_ms`、`cost_tts_prep_ms`、`cost_tts_ms`、`n_tokens` **全部为 null**（19/19）。v2：LLM 线程写入 `prefill_ms`（融合预填充主机时间：异步入队，归因构建才同步）、`spoken_ms`、`non_spoken_ms`、`n_tokens`；编码线程按输入索引写 `vpm_ms`、`apm_ms`、`enc_wall_ms`；Talker 在单元的关闭事件上带 `tts_prep_ms`、`tts_ms`；`ProtocolMetrics` 增加 `queue_depth`（已入流水线未完成的单元数），plain duplex 的每个事件与 FC 的 metrics 事件都带。客户端（`fc-bench.mjs`）白名单同步扩展，`t2w_complete`/`t2w_release` 原样透传。

### 9.5 回放完整性（`bench.mjs`）

事件上限 20000 会静默截断 30 分钟回放，`--timeout 600` 会杀掉它：上限改 200000 并在截断时记 `events_truncated=true`（验证器据此 FAIL），超时按输入数自动计算（8 × 节拍跨度 + 120 s）。plain duplex 的每个事件本就带 `metrics{prefill_ms, generate_ms, wall_clock_ms, …}` 且静音单元以 `kind=listen` 回显 input_id，客户端此前没有记录：现在逐输入记首个回显（listen / audio / text）、引擎 metrics、回显延迟分布与客户端观测的积压曲线（每秒"已发送未回显"数，给斜率）。`check_chat` 要求每个发送的输入都被回显。Chat 的逐单元服务时间由此第一次可测。

### 9.6 定版结果（统一测量版，干净窗口 13:38–14:09，屏保 14:11 启动）

二进制：`m02-t02v2` exe `4e252feb…`（基线，无 G01），`m02-t03v2` exe `7294b59d…`（G01）。两会话冒烟 `S-T03v2-002` 严格验证 PASS（`t2w release close 19/19`，阶段字段 19/19）。

| 场景 | 对数 | commit 均值 | wall_clock 均值 | wall_clock P95 | 首信号均值 | 工具 |
| --- | ---: | --- | --- | --- | --- | --- |
| 002-speed agent：T02v2 → T03v2 | 3 | 16 763 → 12 174 ms，0.726（上界 0.731） | 2 755 → 2 268 ms，0.824（0.831） | 5 328 → 4 546，0.853（0.864） | 22 352 → 16 395，0.734（0.737） | 9/9 · 9/9 |
| 001-backpack agent：T02v2 → T03v2 | 2 | 18 585 → 12 441 ms，0.669（0.672） | 2 523 → 2 000 ms，0.793（0.795） | 4 278 → 3 734，0.873（0.876） | 24 414 → 16 572，0.679（0.682） | 10/10 · 10/10 |

每个会话 19/19/19/19 与 24/24/24/24，统一判定全部通过（PRELIMINARY：2–3 对，blocked 调度）。每单元少用 487 ms（002）与 524 ms（001）。与 M02.1 的旧 T02/T03（17 129→12 847、12 351→6 704）量级一致：v2 的看门狗与额外字段没有可测开销（同日不同批，仅作旁证；正式对照见 `T02old-nc` 与 `B0-nc`）。

### 9.7 每秒输入的时间去哪了（`decode/per_unit_join.py`，T03v2，002-speed，57 单元）

| 阶段 | 均值 ms | P50 | P95 | 占 pipeline | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| 编码 enc_wall（VPM ∥ APM） | 346 | 308 | 458 | 15.5% | VPM 346 决定；APM 216。**与 LLM 解码严格串行**（handler 顺序：上一单元 non-spoken 结束 → 本单元编码器开始） |
| spoken 解码 | 1 015 | 1 049 | 1 357 | 45.5% | 最小二乘：≈85 ms/token，截距 491 ms = 融合预填充的 GPU 排空（`[prof] prefill` 的几十 ms 只是入队） |
| non-spoken 解码 | 868 | **284** | 3 000 | 38.9% | 均值是中位数的 3.1 倍 |
| 残差（LLM 线程预填充主机时间 + 间隙） | 383 | 326 | 557 | — | |

non-spoken 分组：42 个单元 1 步（330 ms，28% 的 non-spoken 时间）；6 个 16 步（1 630 ms，20%）；6 个 25 步（2 502 ms，30%）；3 个 41 步（3 601 ms，22%）。每步 88–102 ms。**26% 的长单元吃掉 72% 的 non-spoken 时间；全部 9 个工具调用单元都在长组（16 步 ×6、41 步 ×3）**，最慢单元 u0009（41 步，pipeline ≈ 5.0 s）。G01 的全部收益在 spoken 截距：T02v2 1 080 → T03v2 491 ms；non-spoken 与编码器不变。Talker 769 ms（n=42）与声码器 773 ms 在其他线程，与解码共享 GPU。

### 9.8 HIP Graph 的第一个事实（同二进制环境 A/B）

`GGML_HIP_GRAPHS=ON`、O5 默认启用变体键（`OMNI_O5_CUDA_GRAPH_VARIANTS`）、gfx1151 通过架构检查——但整条链路没有任何可观测证据证明图在重放（都是 DEBUG 日志，`get_graph_stats` 无人调用）。同一 `m02-t03v2` 二进制、同一客户端，`GGML_CUDA_DISABLE_GRAPHS=1` vs 默认（3 对，PRELIMINARY）：**禁图更快**——commit 均值比 0.965（上界 0.978）、wall_clock 均值 0.9815（0.993）、wall_clock P95 0.931（0.957）、首信号 0.969（0.978），每项上界 <1。默认图路径在 gfx1151 上没有带来发射节省，反而有小额开销。原因由 `graph-stats.patch`（capture / replay / eager / warmup / disabled / 不兼容原因的进程级计数器，每单元打印）的构建回答；暂不采纳禁图，先弄清机制。

### 9.9 本轮阻塞

- ASUS OLED Care 屏保 14:11–16:14 运行（用户程序，不停它）：四个 run 各等满 30 分钟后被正确拒绝，之后 chat / switch / x3 需要在干净窗口重跑（GPU 链 2）。链脚本改为链级暂停：窗口忙时整条链等待，不再逐 run 消耗等待时间。
- `ZCode.exe`（本代理 UI）与 `dwm.exe` 的 3D 渲染会被判为同适配器污染（单采样即 INVALID）：计时链运行期间代理保持静默。
