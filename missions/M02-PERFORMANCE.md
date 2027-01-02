# M02-PERFORMANCE · Ryzen AI Max+ 395 上的全模态异构性能优化

## M02.2 · 策略更新（2027-01-02，按 main `05868c8` 的研发策略）

**先把 Radeon 8060S 的 MiniCPM-o 5.5 推理性能做到极致，再验证 CPU + OpenVINO 扩展异构能力。** 依据：[NPU_INVESTMENT](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/05868c8/docs/performance/NPU_INVESTMENT.md)——只迁视觉到 NPU 最多直接省约 100 ms（音频 204 ms 是这一阶段的下限），而每单元仍需约 2.3 s；先解决解码与预填充。下文 Phase 4（NPU 视觉）与 Phase 6（三设备流水线）**暂缓**，已有导出脚本、分区报告与失败样例保留，待真实模型能在 NPU 执行且视觉编码确实限制响应时再评估重启。

执行顺序改为：

1. **P0 定版**（已完成，[M02_P0_MEASUREMENT §9](../docs/performance/M02_P0_MEASUREMENT.md)）：配对合同、统一判定、Token2Wav 归属 v2、逐单元阶段计时、回放完整性；统一测量版 `m02-t02v2`（基线）与 `m02-t03v2`（G01）。
2. **8060S 第一阶段**：逐单元找出每秒输入的时间去向（编码 / 预填充排空 / spoken 与 non-spoken 解码 / Talker / 声码器）；解码与 HIP Graph 优先（先记录默认路径是否真的建图，再分别验证 LLM 与 TTS 图，不盲开 `GGML_CUDA_GRAPH_OPT`）；小批量 MoE 与预填充（MMQ/MMVQ 分派、G02、G10a、G04b）；并行与语音链路只在与 GPU 争用实测相关时做。冻结 **G-BEST**：每项与直接父版本比较并对最终组合逐项撤回，两个模式各 ≥10 对交替、两个场景分层。**稳定与实时分开判定。**
3. **第二阶段（仅 G-BEST 冻结后）**：唯一问题是把 APM 从 G-BEST 移到 Zen 5 CPU 后，主模型能否更早运行、整段对话等待是否缩短。VPM/LLM/TTS/Token2Wav 保持 G-BEST；先双算再单路；成功卸载时 GPU APM 执行次数必须为零；只有端到端增益可重复且质量不退化才推荐 Hybrid。
4. **统一验收**：两层链路（`bench.mjs` 直连引擎；经原生客户端→Desktop `/ws/interaction`→适配器→网关→引擎→播放端）、30 分钟单一会话、事件分层（计划发送 / 实际发送 / started / committed / 首包 PCM / 非静音 PCM / 进入播放队列 / 设备渲染）、PRD 挑战目标逐项实测。证据等级由数据决定：PRELIMINARY → AB_10 → FINAL，非交替调度与缺指纹封顶 PRELIMINARY，污染或缺事件即 INVALID。
5. Mac 只做可比性审计，无同条件原始配对证据时只报 Ryzen 自身结果。

本节之前的内容保留为 M02 / M02.1 的历史任务说明。

---

目标：在 Windows 原生环境充分利用 Ryzen AI Max+ 395 的 CPU（16 核 Zen 5）、Radeon 8060S（gfx1151，ROCm 10.2 HIP）与 XDNA 2 NPU，让 MiniCPM-o 5.5 的本地全双工视频对话低延迟、稳定、可持续，并以可复现数据与 Apple Silicon Mac 做同条件对照。需求与目标见 [PRD-M02](../docs/PRD-M02.md)。这是持续到完整工程结论的研发任务，不是一次实验。

## 开工前（每次会话）

1. 读 AGENTS.md、README.md、WINDOWS-CODEX.md、本文件、[STATUS.md](../perf/m02/STATUS.md)、[E000 矩阵](../perf/e000/MATRIX.md)。
2. `gh auth status`、`git remote -v`、`git branch -vv`、`git worktree list`、`git status --short`、`gh pr list --state all`。保留用户与其他代理的未提交修改；不杀别人的进程；端口被占先查归属。
3. 确认用户正在使用的客户端（`.local/first/current.json` 或进程列表里的 `llama-omni-server` / `desktop_first.py` / `CPMoRyzen.exe`）并**不要碰它**。
4. 工作树 `<工作树>`，分支 `perf/m02-ryzen-heterogeneous`（基于 PR #11 头部 `f41062b`）。私有 `.local`：`models`、`toolchain` 是指向主仓的 junction（删除只能 `cmd //c rmdir <path>`，不能 `rm -rf`），`engine` 是 OpenBMB/llama.cpp-omni `de250a94` 的私有克隆，`fixtures` 是 E000 的合成回放输入。需要新的引擎试验时在 `.local/engine` 开本地分支，导出补丁到 `perf/m02/patches/`。
5. `python perf/m02/collect_env.py --hash-models` 刷新环境与权重指纹；和 `perf/m02/environment.json` 对比，任何驱动/SDK/DLL 变化都记入 STATUS。
6. 运行 README 两组测试，再开始改动。

## 测量纪律

- 正式基准串行：测前确认无其他引擎、无 clang/ninja/cmake 构建、GPU 占用≈0；否则轮次标 `invalid`，不删除记录。
- 计时不带外部调试器、不开重型 Trace、无并行构建。GPU 时间用 HIP 事件/引擎 `[prof]`，不得用异步提交时间冒充。
- 同一输入字节、同一输入时间节拍。封闭回放（等服务器完成再发下一个）只用于组件能力；持续吞吐必须用开放回放（固定真实节拍）。
- 每个候选：≥3 次交替 A/B 初筛；有价值者 ≥10 次配对；最终配置每模式 ≥25 对独立会话（≥60 s，建议 ≥120 s），每个主要延迟指标 ≥100 个有效事件；另做 30 分钟持续运行、多次冷/热启动、会话切换、内存检查。
- 报告 Mean/Median/P50/P90/P95/P99/Min/Max/σ/95% CI、成功/失败/超时/丢帧次数；配对会话 Bootstrap ≥5000 次、固定种子、保留脱敏原始数据。样本不足要标注。
- 负收益：保留记录、回退候选、进入下一项；组合退化时按单变量反向消融。
- 分开报告：排练、握手、实际推理、硬件归因、可拍摄、已发布。

## 实验账本

每个实验一行追加到 [experiments.jsonl](../perf/m02/experiments.jsonl)，字段：`id`、`phase`、`variable`、`base_experiment`、`repo_commit`、`engine_commit`、`engine_dirty_sha256`、`model_sha256`、`exe_sha256`、`runtime_fingerprint`、`hardware`、`software`、`input_sha256`、`command`、`runs`、`raw_path`（本地 `.local/m02/runs/...`）、`stats_path`、`correctness`、`quality`、`failures`、`conclusion`、`adopted`、`rolled_back`、`date`。汇总到 `results.csv` 与 `summary.json`，所有关键结论可用脚本从原始数据重算。

原始日志、dump、WAV、DLL 留在本机 `.local/m02/runs/`，不提交。用 `python perf/m02/ledger.py append <run目录> --id ... --variable ... --conclusion PASS|FAIL|...` 追加账本。

引擎候选的构建用例在 `perf_ryzen.py` 的 `PATCHED`（`m02-g01`、`m02-g04a`、`m02-g01-g04a`…，源 = de250a94 + windows-compat + `perf/m02/patches/` 组合补丁），在 `.local\perf_build.cmd build --sdk .local\toolchain\rocm --case <用例>`（已加载 vcvars64）下构建；构建与测量不得并行。

## 阶段与交付

| Phase | 必做 | 交付 |
| --- | --- | --- |
| 0 基线 | 审计仓库/PR/客户端；Golden Baseline 指纹（exe、参数、已加载 DLL、模型 SHA256、引擎提交）；核查 `fc=true`；B0 两种模式开放回放 | [RYZEN_BASELINE](../docs/performance/RYZEN_BASELINE.md)、environment.json |
| 1 剖析 | `perf/m02/`：benchmark、collect_metrics、analyze_latency/gpu/cpu/npu、compare_results、generate_report；统一单调时钟时间线，每单元记录 PRD 事件与 CPU Busy/Wait、GPU Active/Idle、Launch、Graph Capture/Replay/Recapture、Memcpy、Sync、NPU、IPC、队列、音频缓冲 | 工具 + analysis |
| 2 MoE 预填充 | 先记录真实运行时矩阵尺寸/类型/专家分布/负载 P50-P95/max/空专家比例/Kernel 路径/MMQ-MMVQ 命中/D2H/同步；再 G01–G10；独立 MoE 微基准 1–512 token × 四种路由分布；每候选报告 kernel 时间、prefill 时间、带宽、利用率、block 数/有效比例、端到端、数值误差、回归 | GPU_OPTIMIZATION、patches |
| 3 Decode/Graph | 拆解每步 kernel 数/Active/Idle/Launch/Replay/Update/Recapture/Sync/MoE/Attention/GDN/RMSNorm/Sampling；D01–D15；LLM/TTS/VPM/APM/Token2Wav 各自独立控制；正确性矩阵（强制轨迹、KV 状态、会话重置、上下文增长、滑动窗口、打断、工具、不同尺寸、跨 ubatch） | GPU_OPTIMIZATION |
| 4 NPU | 检测硬件/驱动；N01 FastFlowLM 视觉塔复用研究（pinned `6dd0cbc`）；N02 GGUF→PyTorch→ONNX（external data）→VitisAI EP，三方参考（GGUF HIP / PyTorch FP32 / ORT CPU），448×448 起步再扩；N03 APM；N04 Token2Wav；首版独立常驻进程 + 共享内存 + 环形缓冲；记录编译耗时、算子归属、回退、传输、对 GPU 并发影响 | NPU_OPTIMIZATION |
| 5 CPU | OpenVINO Runtime 审计（available_devices、CPU 名、query_model、compile、EXECUTION_DEVICES、精度、perf counter、ISA、线程）；C00–C06；线程 2/4/6/8/12/16；APM 语义不变（16 kHz、80 Mel、块边界、首块 padding、K/V、pooling、reset、打断）；首个块/90 s/长静音/切换/插话/边界/重连/多会话 | CPU_OPENVINO |
| 6 流水线 | 帧 k 到达即 NPU 编码，CPU 同时处理音频块，GPU 继续上一单元；按时间戳+input_id 对齐；异步队列、双缓冲、pinned 对照、共享内存、池、事件同步、backpressure、取消；禁止读未来输入/复用过期视觉/错配；打断后旧输出不入队；监控 CPU/GPU/NPU/带宽/内存/频率/温度/队列/欠载/丢帧；三设备功耗竞争逐组合实测 | HETEROGENEOUS_PIPELINE |
| 7 TTS/播放 | LLM 首 token→首 spoken→首 TTS→首 Mel→首 PCM→非静音 PCM→播放队列→WASAPI 渲染的完整链；TTS 独立图、预热、prompt cache、流式；WASAPI 周期 20/40/80 ms 对照；保持原生 24 kHz 与 5 步 DiT | AUDIO_LATENCY |
| 8 高级 | LES 2.0、MTP、投机解码、KV、FA 对照、权重布局、可选其他 GPU 后端（HIP 为主）、编译器（gfx1151 精确、寄存器、occupancy、LDS、Wave32、WMMA） | GPU_OPTIMIZATION |
| 9 消融 | B0/B1/B2/G1–G6/G-BEST/N1–N3/C1–C3/H1–H5/FINAL；不适用的写明技术原因与证据；每个优化贡献多少毫秒、组合是否抵消 | ABLATION_STUDY |
| 10 测试 | T01–T18（合成素材、SHA256、期望、时间线、正确答案、工具参数、响应窗口、失败判定）；Mac 跨平台工具与 [M02-MAC-BENCHMARK](M02-MAC-BENCHMARK.md) | QUALITY_VALIDATION、cross_platform |

## 状态与检查点

[STATUS.md](../perf/m02/STATUS.md) 每完成一个重要阶段更新：已完成/进行中/待执行、发现与解决的问题、当前最佳配置与实测、距目标差距、下一项实验、对应 Commit 与证据路径、验收 A–O 的状态。上下文将尽或跨会话时写完整检查点：环境、分支、最新 Commit、已完成/待完成实验、运行中进程、测试结果、复现命令、下一步。

## 交付

- 所有源码与文档经 `perf/m02-ryzen-heterogeneous` 的 Draft PR 交付（base `desktop/windows-native`），重要里程碑及时提交推送（推送失败重试 3–5 次），不合并，不上游提交；通用优化整理为独立候选 Patch。
- 禁止上传：模型、大二进制、录音、摄像头视频、个人信息、Key/Cookie/Token、公司信息、未脱敏路径、无必要的第三方运行库。暂存前复核 `git diff --cached` 与 `git ls-files`。
- 最终报告 [FINAL_REPORT](../docs/performance/FINAL_REPORT.md)：20 张图表全部由原始数据生成，回答"哪三个优化贡献最大/原理/毫秒/倍数、CPU 与 NPU 实际承担什么、OpenVINO 是否正收益、GPU 瓶颈、剩余空间、是否实时、是否超 Mac、推荐配置、如何启动、哪些值得上游"。
