# M02 · STATUS

更新：2027-01-02 17:05（**M02.2 P0 完成：统一测量版 `metrics-v2` 定版，G01 在新口径下 0.726/0.669 复现；同二进制图 A/B 显示禁图更快；提交 `0d30acc` 已推送 PR #12**。GPU 链 2 与 6 个 v2+gs 候选构建排队中，详见本文末尾"M02.2 检查点"）。此前 06:05 的摘要：

更新：2027-01-02 06:05（Phase 0 完成；G01 采纳；G04a 否决；M02.1 P0 测量体系修复：统计/账本/配对/负载监控/Mac 复算已提交，计时修复 T02 首会话 19 metrics/0 issues；**GPU 测量被 OLED Care 屏保阻断，pipeline 等待干净窗口**）。详见 [M02_P0_MEASUREMENT](../../docs/performance/M02_P0_MEASUREMENT.md)、[MAC_PARITY_AUDIT](../../docs/performance/MAC_PARITY_AUDIT.md)。并发代理协调见 [LOCKS.md](LOCKS.md)。分支 `perf/m02-ryzen-heterogeneous`（基于 PR #11 `f41062b`），工作树 `../m02-perf`，Draft PR **#12**。任务书 [M02-PERFORMANCE](../../missions/M02-PERFORMANCE.md)，需求 [PRD-M02](../../docs/PRD-M02.md)，基线 [RYZEN_BASELINE](../../docs/performance/RYZEN_BASELINE.md)。

## 当前环境（实测，见 [environment.json](environment.json)）

- ASUS ProArt PX13 HN7306EA · Ryzen AI Max+ 395 16C/32T（AVX2/FMA/AVX-512F/AVX-VNNI）· 128 GB LPDDR5X-8000 · Radeon 8060S（gfx1151，驱动 32.0.22032.6002）· NPU Compute Accelerator（PCI 1022:17F0，驱动 32.0.20102.3930）。
- Windows 11 家庭版 26300，VBS 运行中，电源计划 Performance。
- HIP 工具链：THE ROCK ROCm 10.2（`.local/toolchain/rocm`，clang 24.0.0git）；MSVC 14.44.35207（`C:\BuildTools`）；cmake 4.4.4 / ninja 1.13.2（miniconda）；node 24.16.0；Python 3.13.13；pwsh 7.7.1。
- NPU 栈：Ryzen AI Software **1.7.1** 已安装（`C:\Program Files\RyzenAI\1.7.1`，cp312 wheels：onnxruntime_vitisai 1.23.3、onnxruntime_providers_ryzenai 0.11.1、amd_quark 0.11rc1、aianalyzer、vaitrace、quicktest）；System32 `xrt_coreutil.dll 32.0.20102.3931`；Windows 自带 WinML AMD NPU EP 1.8 包。FastFlowLM 要求 NPU 驱动 ≥32.0.203.311，本机更旧（不擅自升级，待 quicktest 实测）。
- 模型：`upstream.json` 的 10 份权重 SHA256 全部一致。

## Golden Baseline（用户正在使用的版本，不得覆盖）

- 客户端：`m01-desktop-first` 工作树（PR #10 `db35d35`）的 `start-desktop.cmd` → `desktop_first.py` → 引擎 + `desktop-first.mjs`（46300/8066/8765）→ Chrome；原生 WinForms 客户端（PR #11）经 `ws://127.0.0.1:46300/ws/interaction` 接同一桥接。
- 引擎：`R1-675b7234f250\llama-omni-server.exe`（sha256 `675b7234f250…`；de250a94 + windows-compat + audio-6da8aec9），`-ngl 99 -c 16384 -b 2048 -ub 512`，端口 19095；加载 R1 运行库（exe 旁 amdhip64_7/rocm_kpack/amd_comgr；SDK rocblas/hipblas），私有内存 ≈28 GB。
- M02 的 B0 二进制与之字节一致（runner 在自己的 `.local/perf/e000/rt/R1-675b7234f250` 暂存并校验）。

## B0 结论（002-speed-main，19 单元，同模式暖机进程，预热会话不计）

| 模式 | 会话 | 发送→commit | 发送→首非静音 PCM | 每单元服务时间 | 工具 |
| --- | --- | --- | --- | --- | --- |
| Video Agent（fc=true） | 3 / 57 单元 | P50 18.9 s · P95 36.0 s | P50 24.4 s · P95 37.1 s | P50 2.6 s · P95 5.1 s | 9/9 |
| Video Chat（fc=false） | 3 / 39 个有语音单元 | 无 commit 事件 | P50 13.2 s · P95 19.0 s | 无 metrics | 无（设计如此） |

- 两种模式都不实时：服务时间 >1 s 节拍 → 排队线性增长。chat/agent 首音比 0.53（Bootstrap 上界 0.545），chat 更快但非解决方案。
- 模式切换 = 整模型重载（agent→chat 同进程 init 39.9 s；同模式重连 1.7–3.9 s）。
- 目标差距：A3/A1 需要每单元 ≈0.4–0.6 s，即比 B0 快 4–6×。
- 001-backpack（24 单元）：agent commit P50 19.8 s · P95 39.9 s（2 会话/48 单元，工具 10/10）；chat 首非静音 PCM P50 14.4 s · P95 24.4 s（26 单元）；chat/agent 首音比 0.62（上界 0.682）。
- 批次（按账本 `ledger.py summary --prefix B0` 复算，见 [LEDGER_CHANGES](LEDGER_CHANGES.md)）：5 轮冷启动、16 个会话全部完成（5 预热、10 正式性能会话、1 切换实验）；工具调用 30 次全部有效，其中正式性能会话 19 次（002-agent 9 + 001-agent 10），切换实验预热会话 3 次，预热会话 8 次。此前写的"14 个会话 / 24/24"口径不明，已作废。

## fc 审计结论

- `windows-native/Session.cs` 原硬编码 `fc=true`；上游 `o5-adapter` 已有 `session.start.fc`（false → 无 tools、`fc_duplex=false`、旁路 one-in-flight ACK）。
- **本 PR 已给原生客户端加"交互模式"下拉框**（视频智能体 / 普通视频对话，挂断时可切换，`--self-test`/`--window-test` 通过，实机真人体验 NOT_TESTED）。
- Desktop 路径真实 init 与 E000 探针不同；M02 一律用 `perf/m02/bench.mjs` 的 `desktopInit`。

## 任务状态

| 项 | 状态 | 证据 |
| --- | --- | --- |
| 仓库/PR/分支审计；保护 Golden Baseline；独立工作区；环境检测；fc 审计 | 完成 | PR #5–#11 全部 OPEN DRAFT；`environment.json` |
| PRD / 任务书 / Mac 任务书 / docs/performance/* / 四份调研 | 完成 | 本 PR |
| B0 基线（两模式、两素材、切换成本） | 完成 | `.local/m02/runs/`、`experiments.jsonl`（5 条） |
| Phase 1 工具：bench / run_bench / analyze_latency / ledger / collect_metrics / cross_platform stats | 完成（待接入 run_bench 自动采样） | `perf/m02/` |
| 客户端模式选择 | 代码完成，真人体验 NOT_TESTED | `windows-native/App.cs`、`Session.cs` |
| 上游 MoE 补丁取回（AMD PR 25/32/39/63） | 完成（已手工移植 G01/G04a） | `perf/m02/patches/` |
| NPU 可用性实证（Ryzen AI 1.7.1 quicktest + EP 分区报告：400 节点 → NPU 398） | PASS | `docs/performance/NPU_OPTIMIZATION.md` §5.1、`evidence/npu/` |
| Phase 2 G01（PR 39 移植） | **PARTIAL_IMPROVEMENT，采纳**：commit P50 18.9→13.9 s，服务时间 2.62→2.11 s（比值上界 0.71/0.81） | 账本 `G01-002-agent`、`docs/performance/GPU_OPTIMIZATION.md` §6.1 |
| Phase 2 G04a（PR 25）、G01+G04a | **NO_VALID_GAIN，回退**（vs B0 比值 1.04；叠在 G01 上 1.10） | 账本 `G04a-002-agent`、`G01G04a-002-agent`；`docs/performance/GPU_OPTIMIZATION.md` §6.2 |
| Phase 2 G02（PR 63 紧凑 MoE 网格） | 已手工移植为补丁，未构建（组合包 `apm-fix+g01+g02.patch`） | `perf/m02/patches/` |
| OpenVINO 可用性审计（2026.5.1 在 Zen 5 上走 AVX-512 BF16 内核） | PASS（仅可用性） | `docs/performance/CPU_OPENVINO.md` §5.1、`evidence/cpu/` |
| M02.1 P0 计时修复（PR #9 最小移植，`fc_unit_index` 在两段 decode 后读取） | 源码机理已证实（`duplex_prefill` 仅入队；19 单元 → 18 metrics/18 issues 完全吻合）；补丁与 `m02-t02`/`m02-t03` 已注册，构建中 | `perf/m02/patches/metrics-index.patch`、`tests/test_perf.py` |
| M02.1 P0 统计/账本 | 线性插值分位数、会话配对 bootstrap（Mean/P50/P95 分别）、严格配对合同、PRELIMINARY 分级、账本重生成（`experiments.v1.jsonl` 留档） | `analyze_latency.py`、`pairing.py`、`compare_results.py`、`ledger.py`、[LEDGER_CHANGES](LEDGER_CHANGES.md) |
| M02.1 P0 测量污染（PID 19384） | 已定性（NPU，非 8060S）；B0-002-chat/switch、B0-001-chat 测前快照含它，结果保留并标记 | `evidence/npu/adapter-luid-mapping.json`、`collect_metrics.py` |
| M02.1 P0 Mac 基准复算 | 120/120 个数字与 Anionex aggregates 一致；decode 67.5 tok/s 为已发布值（原始 JSON 不含） | `mac_recompute.py`、`evidence/mac/m5-pro-48gb-recompute.json` |
| Phase 3–10 | NOT_TESTED | — |

## 验收 A–O

A PASS（B0 两模式基线已建立，Desktop 口径）· B PASS（热点：MoE 预填充 kernel 与解码发射数，E000 op-trace + B0 服务时间）· C 进行中（G01 PARTIAL_IMPROVEMENT；其余 NOT_TESTED）· D–L NOT_TESTED · M 进行中（Draft PR #12）· N 进行中 · O NOT_TESTED。挑战结论：PARTIAL_IMPROVEMENT（G01 −19% 服务时间；距目标仍差 3–5×）。

## 已发现问题

1. E000 探针配置 ≠ 用户真实 Desktop 配置 → 已改为 Desktop 口径重测。
2. 桌面客户端 fc 固定开启 → 已加模式选择；plain 模式以排队延迟代替丢单元。
3. 引擎 `fc_mode` 变化触发整模型重载（≈40 s）→ **根因已定位**：`create_session_octx` 在仅 `fc_mode` 不同时仍走 `omni_free` + `omni_init`，`shared_models` 最后一个引用被释放，19.7 GiB 权重整个重载；日志显示真正建会话上下文只需 ≈1 s。引擎已有 `omni_init_from_models(shared_ptr<omni_models>, …, fc_mode)`，补丁 `fast-switch.patch`（用例 `m02-fastswitch`，基于 T03）在切换时跨过 free/init 继续持有权重集，只重建会话上下文（KV、采样器、FC 状态机、流水线都是新的，无残留）。构建中；`FASTSWITCH-agent-chat`/`chat-agent` 排在 pipeline4，目标是切换 ≤5 s。
4. `WorkloadsSessionHost.exe`（Windows 自带）会短暂以 43–65% 占用一个 compute 引擎 → **已定性：它在 NPU（LUID `0x138e4`，仅 compute）上跑自己的模型，不在 8060S**（`evidence/npu/adapter-luid-mapping.json`）；与 GPU 共享内存带宽/功耗，属低等级污染。现在每轮按适配器记录外来负载（`load.json`），同适配器外来 ≥5% 或其他适配器 ≥20% 即判 INVALID。
5. AMD 上游补丁不能直接 `git apply` 到 de250a94（上下文不同）→ 需手工移植（PR 39 仅 13 行，`expert_bounds`/`nchannels_y` 字段已存在）。
6. `tests/scene.test.mjs` 绑定 8765，用户 Desktop 实例在用时无法运行（按约定不停他人进程）。

## 当前最佳配置与实测

- 最佳：`m02-g01`（B0-fixed + G01 补丁，exe `a489bcdd…`，R1 运行库）。Video Agent 002-speed：commit P50 13.9 s / P95 26.0 s，服务时间 P50 2.12 s / P95 4.34 s，首非静音 PCM P50 18.1 s，工具 9/9。
- 距目标：A3（commit P50 ≤ 420 ms）仍差 ≈33×（排队放大后），根本约束是服务时间 2.1 s → 需 ≈0.4–0.6 s（再快 3–5×）。

## 下一项实验

1. M02.1 P0（ZCode）：T01 = 原始 B0 二进制 + 当前客户端重跑（严格合同基线）；T02/T03 构建 → 002-speed/001-backpack/普通双工/工具双工/长会话/重连验证矩阵（19/19/19、24/24/24、0 映射错误）→ 测量修复版 vs 原始版的性能等价比较 → 之后所有正式 kernel 对照用修复版。
2. M02.1 P0：G01 tile 分派的环境变量门控插桩（归因构建）、Mac 源码差异审计与 MAC_PARITY 测试集。
3. Phase 2（Codex）：`m02-g01-g02` 构建并与 G01 配对比较；G04b（PR 32）移植。
4. Phase 3–5：Decode D00/D01/D02 与逐 kernel timeline；VPM ONNX 导出 V00–V06；APM C00–C06。

## 检查点（跨会话续做）

- 提交：`4efd9cd`（Phase 0 完成、G01 采纳、NPU/OpenVINO 可用性 PASS）。工作树 `../m02-perf`；私有 `.local`（junction models/toolchain；engine 克隆 de250a94，origin 已设为 OpenBMB URL；`perf/src-m02-*` 为构建用 worktree；`m02/runs` 证据；`m02/venv-npu`、`m02/venv-ov`）。
- **并发代理**：2027-01-02 01:50 起两个代理（Windows Codex、ZCode）在同一工作树推进 M02.1。规则与分工写在 [LOCKS.md](LOCKS.md)：`run_bench.py` 持 `BENCH.lock`，检测到编译进程/他人引擎/他人基准时拒绝测量；`perf_ryzen.py build` 等 `BENCH.lock` 释放后再取 `BUILD.lock`。Git 只暂存各自文件。
- G04a / G01+G04a 的 run 由 ZCode 会话的链产出（`G04a-002-agent`、`G01G04a-002-agent`），Codex 会话复算并记账（`1ce7ebd`）。
- ZCode 当前（08:30）：屏保 02:26–07:18 结束后拿到第一个干净窗口，T 系列完成 8/14：002-speed **T03（G01+计时修复）commit 均值 12.8 s / P50 13.9 s / P95 26.0 s，首信号 P50 3.21 s**，对 T02（B0+修复）−25%；001-backpack −46%；plain duplex 首信号 −35%；计时修复不改性能（比值 1.017，上界 1.027）；逐单元 19/19/19/19 与 24/24/24/24 验证通过，原版 B0 复现 23。全部 PRELIMINARY（2–3 对）。新发现并修复：Token2Wav 归属只留最后一个事件（`metrics-t2w.patch`，T02-t2w/T03-t2w 已构建）；V06 的 0.37 是设备预处理路径 `inp_raw` 回读问题而非模型（PyTorch 塔对引擎逐阶段 0.998）；tile 方向应为 28 行×36 列，36×28 产物作废。T01b-002-agent 被本代理 UI 污染作废。后续：switch/x3/ATTRIB 与 G10a/D00/Phase 8/MAC_PARITY/G02/KNOBS 队列运行中；之后 pipeline9 自动做 ORT v6、28×36 导出、ORT A/B、t2w 功能矩阵、OpenVINO APM 构建、Quark。新增流程：`--functional`、`CPU.lock`。
- 用户 Desktop 实例（PID 18536/59620/66332）全程未动。

- 分支/提交：`perf/m02-ryzen-heterogeneous` @ 最新 PR #12 提交；工作树 `../m02-perf`；私有 `.local`（junction: models/toolchain；engine 克隆 de250a94；fixtures；m02/runs、m02/packets）。
- 运行中进程：无 M02 进程（B0 批次已结束）；用户 Desktop 实例（PID 18536/59620/66332）保持不动。
- 复现：`perf/m02/README.md`；B0 数字重算：`python perf/m02/analyze_latency.py .local/m02/runs/<run> --compare chat:agent`。

## M02.2 检查点（ZCode，2027-01-02 17:05）

分支 `perf/m02-ryzen-heterogeneous` @ `0d30acc`（已推送，Draft PR #12）。工作树 `../m02-perf`。

- **P0 完成**（[M02_P0_MEASUREMENT §9](../../docs/performance/M02_P0_MEASUREMENT.md)）：配对合同（模型哈希检查移出错误分支、新增 interval/slices/vendor_env/运行库/init 摘要、单开关同二进制、blocked vs alternating）；统一判定 `compare_results.py::run_verdict`（INVALID 退 3）；引擎补丁 `metrics-v2.patch`（T2W 单路径发布 + 看门狗 + 打断哨兵 + 逐单元阶段计时 + queue_depth）；客户端记录 plain duplex 每个回显与积压曲线。账本 22 条。
- **定版**：`m02-t02v2`（exe `4e252feb…`，无 G01）vs `m02-t03v2`（`7294b59d…`，G01），干净窗口 13:38–14:09：002-speed agent commit 均值 16 763 → 12 174 ms（0.726，上界 0.731）；001-backpack 18 585 → 12 441（0.669，0.672）；每单元 wall_clock 少 487 / 524 ms；全部会话通过统一判定（PRELIMINARY，blocked）。
- **图 A/B**（同一 `m02-t03v2`，`GGML_CUDA_DISABLE_GRAPHS=1` vs 默认，3 对）：禁图更快——commit 均值比 0.965（上界 0.978），wall_clock P95 0.931（0.957）。默认 HIP 图路径在 gfx1151 无收益。`graph-stats.patch` 构建回答原因。
- **逐单元表**（T03v2，002，57 单元）：编码 346（15.5%，与解码串行）+ spoken 1 015（截距 491 = 预填充排空，≈85 ms/token）+ non-spoken 868（均值 vs 中位 284；26% 长单元占 72%，**9 个工具调用单元全在长组**）。G01 只降 spoken 截距 1 080 → 491。
- **屏保**：OLED Care 14:11–16:14 使 chat/switch/x3 四个 run 各等 30 分钟后被拒（正确）。新链脚本链级暂停。
- **进行中**：构建链 2（`m02-t03v2-gs` ✓ `cec8ef97…`、`m02-t02v2-gs`、`m02-t03v2-knobs`、`m02-g01g02-v2`、`m02-t03v2-wmma`、`m02-attrib-g01-v2`，全部 v2 + graph-stats）→ GPU 链 2（`.local/m02/gpu2_chain.sh`：GS 图计数、KN-DEF/OFF、D00 llama-bench、GS-T02、G01G02、WMMA、chat 定版、B0/T02-old + 新客户端（开销与 T01b）、switch、x3、ATTRIB）。
- OpenVINO APM 补丁已重建并通过语法检查（`ov-apm.patch`，`inputs_size()` 在 2026.x 已移除）；**P2 性能实验按任务书等 G-BEST 冻结后再开**。30 分钟回放包 `.local/m02/packets/002-speed-30min.json`（1 805 单元）已生成。
- 续跑：`cat .local/m02/build-chain-v2b.log .local/m02/gpu2-chain.log`；分析命令见 §9；账本 `python perf/m02/ledger.py append <run> …`。

### M02.2 检查点更新（ZCode，2027-01-02 19:15，提交 `801f4a9`）

- **根因**：HIP 构建的 ggml 后端注册名是 `GGML_CUDA_NAME`="ROCm"，O5 的 `omni_o5_enable_cuda_graph_variants()` 用 `ggml_backend_reg_by_name("CUDA")` 查找 → 空指针静默返回 → **8060S 上图变体键从未启用过**（这也是链 2 计数器一行都没打印的原因）。`rocm-reg-name.patch` 修复查找（`OMNI_O5_CUDA_GRAPH_VARIANTS=0` 可回到旧行为，同二进制 A/B）；`graph-module.patch` 提供按模块开关（`OMNI_O5_GRAPH_LLM` / `OMNI_O5_GRAPH_SPEECH`）。构建链 3 → GPU 链 3 做五臂对照。
- **链 2 有效结论**（账本 36 条）：G02 在 G01 之上 commit 均值 0.866（上界 0.880，2 对），wall_clock 0.927 → 进入候选链；`GGML_M02_MMVQ_OFF=1`（小批量改走 MMQ）更慢 1.125 → 默认 MMVQ 正确，否决；Chat 定版 G01 wall_clock 0.757（上界 0.784）、首信号 0.559，**Chat 每单元服务时间 1 680 → 1 270 ms，发送期积压斜率 +22.5 → +14~16/min**；T01b 重跑按设计 INVALID（复现 19/19/19/18），索引修复无可测开销；同二进制早晚批次漂移 ~9%，只有同批次配对算数。
- **归因运行**（`OMNI_ATTRIB_SYNC=1`）：预填充真实设备时间 **608 ms/单元**（普通构建看到的 49 ms 只是入队）；同步后 spoken **60 ms/token**，非同步 85–91 → 差值是 LLM 与 Talker/声码器的 GPU 争用；non-spoken 85–87 ms/步。MMQ trace：18 840 次发射全是预填充（解码全 MMVQ），**每专家 ~3 token 对最小 tile 16**。
- 待办：链 3 结果 → 图结论 → G-BEST 冻结（≥10 对交替）→ 30 分钟会话 → P2 OpenVINO → 验收 → 文档。
