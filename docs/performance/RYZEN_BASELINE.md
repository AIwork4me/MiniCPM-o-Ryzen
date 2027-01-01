# RYZEN_BASELINE · B0 真实基线

状态：2026-01-02 Phase 0，**B0 已在用户实际使用的引擎字节上建立**（002-speed 与 001-backpack 各两种模式，另测模式切换成本）。所有数字来自 `.local/m02/runs/`（本机）并由 [analyze_latency.py](../../perf/m02/analyze_latency.py) 从逐单元行重算；账本 [experiments.jsonl](../../perf/m02/experiments.jsonl)。

## 1. 被测对象（Golden Baseline，未改动）

| 项 | 值 |
| --- | --- |
| 引擎 | OpenBMB/llama.cpp-omni `de250a94` + windows-compat + audio-6da8aec9（numstat +132/−13），exe sha256 `675b7234f250…`，75,784,704 B |
| 运行库 | R1：exe 旁同 SDK `amdhip64_7 10.0.3686.0` / `rocm_kpack` / `amd_comgr 3.5.0.0`；SDK 的 `rocblas 5.8.0.0`、`hipblas 3.8.0.0`、`libhipblaslt 1.5.0.0`、`rocsolver 3.38.0.0`；System32 `libomp140` |
| 参数 | `-m MiniCPM-o-5_5-Q4_K_M.gguf -ngl 99 -c 16384 -b 2048 -ub 512`（与用户 Desktop 实例完全一致） |
| 模型 | Q4_K_M `20988ab7…`，配套 F16 权重 10 份 SHA256 全部一致 |
| 硬件/系统 | ProArt PX13 · Ryzen AI Max+ 395 · 8060S gfx1151（驱动 32.0.22032.6002）· 128 GB · Win11 26300 · VBS 运行中 · 电源计划 Performance |
| 并存负载 | 用户的 Desktop 实例常驻（引擎 PID 59620，私有 28 GB，GPU 空闲）；测前/测后 GPU compute 引擎占用 0 |

## 2. 基线口径（与 E000 的差异）

- `session.init` 按 **Desktop 路径真实内容**：`protocol_version 5`、`input_mode omni`、`mode full_duplex`、`generate_audio`、`tts_prompt_audio`、`config.decoding_policy constrained_decoding`；agent 另有 tools、参考音段、`config.non_spoken_scheduling quality`；chat 为 `fc_duplex false`、无 tools、带 `system_prompt`/`voice` 垫片。引擎回报 `max_spoken_tokens 24`、预算 listening 45 / speaking 25、`decode_mode greedy`。
- E000 直连探针用的是 `config:{max_spoken_tokens:64, decode_mode:argmax}`，不是用户配置；其数字保留为 E000 口径，不与本文混用。
- 开放回放：第 i 单元在 `t0 + i·1000 ms` 发出；同模式会话共用一个暖机进程（第 0 个会话为预热，不计入）；每轮一个冷启动引擎。
- 指标：`commit_ms` = 发送→`response.unit.committed`（仅 agent）；`start_ms` = 发送→`started`；`signal_ms` = 发送→首个非静音 PCM 到达客户端（agent 按 metrics 归属，chat 按回显 `input_id`）；`generate_ms` 为引擎每单元服务时间。

## 3. 002-speed-main（19 单元，含 3 次工具调用）

| 模式 | 会话 / 单元 | commit P50 / P95 | start P50 / P95 | 服务时间 P50 / P95 | 首非静音 PCM P50 / P95 | 工具 |
| --- | --- | --- | --- | --- | --- | --- |
| Video Agent（fc=true） | 3 / 57 | 18851 / 35960 ms | 13396 / 33621 ms | 2590 / 5078 ms | 24426 / 37075 ms | 9/9 正确 |
| Video Chat（fc=false） | 3 / 39 个有语音的单元 | 无 commit 事件 | — | 无 metrics | 13233 / 19031 ms | 无（设计如此） |

chat 模式每个会话 19 单元中 12–14 个得到语音，共 41 次 `response.done`；引擎 `[prof]` 中位：VPM 333 ms、APM 207 ms、TTS Talker 1003 ms。配对 Bootstrap（3 对会话，5000 次，种子 20260102）：首非静音 PCM 的 chat/agent 延迟比 0.53，单侧 95% 上界 0.545 < 1——**chat 显著更快，但仍为 13 s 量级，不实时**。

引擎 `[prof]` 中位（agent 76 单元）：VPM 342 ms、APM 234 ms、prefill 提交 15 ms（异步）、spoken 1532 ms、non-spoken 527 ms（中位 1 步，最大 41 步）、TTS Talker 675 ms、Token2Wav 0.9 ms；冷启动 init 2.1 s + 系统预填充 4.4 s（另有权重加载 ≈36 s）。私有字节加载后 28.0 GB，整个批次无漂移。

## 4. 结论（B0）

1. **两种模式都不实时**：每单元服务时间 ≈2.6 s（P95 ≈5.1 s）> 1 s 节拍，19 秒输入在 agent 模式下提交延迟 P50 ≈19 s、P95 ≈36 s，首音 P50 ≈24 s。根因与 E000 一致（MoE 预填充 kernel、解码 kernel 发射数），现在是用户真实配置下的数字。
2. **chat 模式不丢单元但同样排队**：plain 双工旁路 ACK 门控，延迟约为 agent 的一半，仍随对话时长线性增长；不是解决方案，只是去掉丢帧。
3. **目标差距**：A3（commit P50 ≤ 420 ms / P95 ≤ 680 ms）需要把每单元服务时间压到 ≈0.4–0.6 s，即比 B0 快 4–6×；A1（≤650 ms/s 输入）同理。这是 Phase 2/3 的量化目标。
4. 工具调用正确率 100%（12/12 含预热会话），可作为后续优化的正确性回归基线。

## 5. 模式切换成本与 001-backpack-main

- **模式切换 = 整模型重载**：同一引擎进程 agent→chat（`B0-002-switch`）第二个会话 `init_ms` **39926 ms**，与冷启动（37543 ms）同级；而同模式连续会话只需重连：agent 3.9 s、chat 1.7 s。引擎的共享上下文复用条件要求 `fc_mode` 相等（`ws_handler.cpp:1048-1050`）。产品含义：Video Chat / Video Agent 在开局选定、引擎按模式常驻；要支持即时切换需引擎侧允许跨 fc 复用上下文（上游改进候选）。
- 001-backpack-main（24 单元，含打断；agent 2 会话 / 48 单元，chat 2 会话 / 26 个有语音单元）：agent commit **P50 19.8 s · P95 39.9 s**，服务时间 P50 2.0 s · P95 4.8 s，工具 10/10；chat 首非静音 PCM **P50 14.4 s · P95 24.4 s**，`response.done` 33 次；chat/agent 首音比 0.62（Bootstrap 单侧上界 0.682，2 对会话）。引擎 `[prof]` 中位：VPM 333 ms、APM 237 ms、TTS 658 ms。
- 两套素材、两种模式共 5 轮冷启动、14 个会话全部完成，工具调用 24/24 有效；全部数字见账本 `B0-00{1,2}-{agent,chat}`、`B0-002-switch`。

## 6. 复现

见 [perf/m02/README](../../perf/m02/README.md)；`python perf/m02/run_bench.py <B0 参数> --sessions warm:agent,agent,agent,agent --label B0-002-agent`，chat 同理；`python perf/m02/analyze_latency.py <run>`；`python perf/m02/ledger.py append <run> ...`。
