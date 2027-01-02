# PRD · M02：MiniCPM-o 5.5 在 Ryzen AI Max+ 395 上的异构性能优化

状态：Draft（2027-01-02 起；**M02.2 策略更新见 §10**）。任务书见 [M02-PERFORMANCE](../missions/M02-PERFORMANCE.md)，进度与检查点见 [perf/m02/STATUS.md](../perf/m02/STATUS.md)。

## 1. 背景

M01 已让 MiniCPM-o 5.5（35B-A3B，Q4_K_M）在 Windows 原生 HIP（ROCm 10.2，Radeon 8060S / gfx1151）上跑通本地全双工视频对话，但响应偏慢。E000 的算子级剖析给出的热点：

| 片段 | 实测（E000，op-trace） | 含义 |
| --- | --- | --- |
| 81 token 融合预填充 | ≈1027 ms GPU | 其中 MoE `MUL_MAT_ID` ≈700 ms（≈19 GB/s，D2D roofline ≈90 GB/s） |
| 解码每步 | ≈80–90 ms | ≈931 个 kernel 发射主导，MoE 仅 ≈8 ms |
| 视觉 VPM / 音频 APM | ≈315 / ≈140 ms | 并行 |
| TTS Talker | ≈834 ms | 全局开图优化后恶化到 2704 ms |
| 每单元服务时间 | ≈1.6–1.9 s | 大于 1 s 节拍，必然排队 |
| 冷启动 | ≈36 s | 288 次大张量 20.3 GiB 同步 H2D（≈0.72 GB/s） |

上游 Desktop 适配层（o5-adapter）在工具双工下默认 one-in-flight ACK 流控：引擎每单元慢于 1 s 就丢最旧单元（M01 smoke 19 个单元只到 13 个）。关工具（`session.start.fc=false`）会旁路该队列，但不解决服务时间本身。

M02 的目标是用 CPU（16 核 Zen 5）、XDNA 2 NPU、Radeon 8060S 三者的协同，把关键路径服务时间压到 1 s 节拍以内，并建立可与 Apple Silicon Mac 做同条件对照的证据链。

## 2. 用户与场景

- 使用者本人，在一台 ASUS ProArt PX13（Ryzen AI Max+ 395，128 GB）上双击启动 Windows 独立客户端，戴耳机进行本地视频/语音对话；不依赖 Chrome，不联网推理。
- 两种交互：
  - **Video Chat**（普通双工，`video=true, fc=false`）：自然语言、音频、画面、实时打断。
  - **Video Agent**（工具双工，`video=true, fc=true`）：工具调用与完整智能体交互（现有能力）。
- 竞争基准：MacBook Pro M5 Pro 48GB（正式对手）、Apple M5 32GB（参考）、M5 Max（未来）。公开数据见 [MAC_BASELINE](performance/MAC_BASELINE.md)。

## 3. 产品要求

1. 保留现有 Windows 客户端能力：双击启动、麦克风、摄像头/屏幕画面、语音输出、实时打断、多轮对话、视觉理解、工具调用、一键停止、异常恢复、设备选择、音频测试、摄像头测试、模型预热、日志导出。
2. 交互模式选择：Video Chat / Video Agent，客户端可见、可切换，启动时明确显示当前模式。默认模式由实测决定，但两种模式都保留。
3. 性能模式：Stable（当前稳定版，用于回滚）/ GPU Optimized / Hybrid / Auto。**只有实测通过的模式才出现在界面**；Auto 只在已存在本机调优结果时生效。
4. 可选实时性能面板：模型、量化、GPU、GPU/CPU 使用率、NPU 是否实际执行、内存、VPM/APM/Prefill/Decode tokens/s/TTS 耗时、首音延迟、排队长度、丢帧数、当前配置。测不到的字段显示 N/A，禁止模拟值；默认关闭或轻量。
5. 一键回退 Stable；任何候选版本可独立启动、独立测试。

## 4. 性能目标

| 编号 | 指标 | 目标 | 口径 |
| --- | --- | --- | --- |
| A1 | 普通双工每秒输入的平均关键路径服务时间 | ≤ 650 ms | 按真实输入时长计，排除纯等待，不扣除资源竞争等待 |
| A2 | 工具双工每秒输入的平均关键路径服务时间 | ≤ 850 ms | 同上 |
| A3 | FC 单元提交延迟 | P50 ≤ 420 ms，P95 ≤ 680 ms | 实际发送到 `response.unit.committed` |
| A4 | 用户说完到听到有效回答 | P95 ≤ 1500 ms | First Audible Response Latency |
| A5 | 画面变化到听到正确视觉回应 | P95 ≤ 1800 ms | Visual Response Latency，需正确识别 |
| A6 | 打断到旧回答最后一个可听样本 | P95 ≤ 300 ms | Barge-in Latency |
| A7 | 连续视频聊天 | ≥ 30 分钟，丢弃 0 / 重复 0 / 欠载 0 / 崩溃 0 | 开放回放，固定真实节拍 |
| A8 | 指定工具调用正确率 | 100% | 名称、参数、顺序、回执 |
| B1 | Decode | > 75 tokens/s | 匹配模型、输入与解码条件 |
| B2 | 81 token 融合预填充 | < 210 ms | GPU 时间，HIP 事件 |
| B3 | MoE 专家矩阵耗时 | ≤ 原始基线 25% | 相对 B0 |
| C1 | 对 Mac：首音/视觉响应 P50、P95 | 各至少降低 10% | 同条件配对会话 |
| C2 | 对 Mac：打断延迟 | 不高于对手 | 同条件 |
| C3 | 质量、正确性、画面细节、音频自然度、工具、稳定性 | 无退化 | 与对手比较 |
| C4 | Ryzen/Mac 延迟比单侧 95% Bootstrap 上界 | < 1 | 配对会话，≥ 5000 次重采样，固定种子 |

A/B 为挑战目标，不预设可达；C 在缺少 Mac 实测时标记待验证。

## 5. 质量红线

不得通过以下方式获得性能：降低视频分辩率、减少视频输入、丢输入帧、跳过视觉编码、复用过期视觉结果、关闭语音合成、关闭必要工具调用、缩短回答、预生成语音、固定回答、提示音冒充首音、禁止打断、缩短上下文、更换更弱模型、云模型、用异步提交时间冒充设备时间、删除失败样本、只展示最佳单次、CPU 回退冒充 NPU、用别的模型的加速比。有损研究（降分辩率、减采样、再量化）只能进独立的 Efficiency Mode 实验组。

工程红线：不升级系统驱动、不改 BIOS、不关安全功能、不替换系统 DLL、不破坏现有运行环境；额外依赖装在项目私有环境；不覆盖用户正在使用的客户端；不往 OpenBMB/AMD 上游直接提交。

## 6. 研究范围（Phase）

| Phase | 内容 | 产出 |
| --- | --- | --- |
| 0 | 审计、保护基线、工作区、B0 基线（fc=false / fc=true） | RYZEN_BASELINE、environment.json |
| 1 | 统一剖析体系（单调时钟时间线、每单元事件、CPU/GPU/NPU 归因） | perf/m02/*.py、analysis |
| 2 | 8060S MoE Prefill 核心优化（G01–G10）+ MoE 微基准 | GPU_OPTIMIZATION、patches |
| 3 | Decode 与 HIP Graph 深度优化（D01–D15），LLM/TTS/VPM/APM/Token2Wav 独立控制 | GPU_OPTIMIZATION |
| 4 | XDNA 2 NPU 视觉编码（N01 FastFlowLM、N02 ONNX+VitisAI EP、N03 APM、N04 Token2Wav） | NPU_OPTIMIZATION |
| 5 | CPU + OpenVINO（C00–C06，线程 2–16） | CPU_OPENVINO |
| 6 | CPU+NPU+GPU 异构流水线 | HETEROGENEOUS_PIPELINE |
| 7 | TTS 与播放体验（首音、WASAPI 周期 20/40/80 ms） | AUDIO_LATENCY |
| 8 | 高级优化（LES、MTP、投机解码、KV、FA、布局、编译器） | GPU_OPTIMIZATION |
| 9 | 消融矩阵（B0/B1/B2/G1–G6/G-BEST/N1–N3/C1–C3/H1–H5/FINAL） | ABLATION_STUDY |
| 10 | 测试集 T01–T18、统计（Bootstrap ≥ 5000）、Mac 跨平台工具 | QUALITY_VALIDATION、cross_platform |

## 7. 验收

A 客户端基线 · B 热点归因 · C MoE 优化 · D Decode/Graph · E TTS · F NPU 视觉 · G OpenVINO · H 异构消融 · I 正确性 · J 30 分钟 · K 客户端集成 · L Mac 工具 · M Draft PR · N 报告与数据 · O 前三加速方案。每项状态只用 PASS / FAIL / BLOCKED / NOT_TESTED；挑战结论用 MAC_BEATEN_VERIFIED / RYZEN_TARGET_MET_MAC_PENDING / PARTIAL_IMPROVEMENT / NO_VALID_GAIN。详见 [STATUS.md](../perf/m02/STATUS.md)。

## 8. 非目标

- 不做 Windows 安装包分发、云推理、模型再训练、模型替换。
- 不修改上游协议语义；需要上游配合的改动整理成独立候选 Patch。
- 不代替使用者公开发布或投稿。

## 9. 依赖与风险

- 机器上常有 M01 部署的 Codex 与用户本人的实例并发占用 GPU；正式基准必须串行，测前检查无其他引擎/构建进程，否则该轮无效。
- Windows 上 ROCm 的 profcmd/rocprof 能力受限；GPU 时间以 HIP 事件 + 引擎 `[prof]` 行为准，必要处用 ETW/WPR 辅助；外部调试器会让 GPU 阶段慢约 7×，计时不带调试器。
- NPU 栈（Ryzen AI Software / VitisAI EP / XRT）与 ROCm 的 DLL 共存风险：首版 NPU 集成用独立常驻进程 + 共享内存。
- GitHub 网络受限（api 可用、git 可能挂起）：上游源码经 `gh api` 获取并校验 blob SHA。

## 10. M02.2 策略更新（2027-01-02，按 main `05868c8`）

**先把 Radeon 8060S 的推理性能做到极致，再验证 CPU + OpenVINO 扩展异构能力。** §6 的 Phase 顺序据此调整：Phase 4（NPU 视觉）与 Phase 6（三设备流水线）暂缓，成果保留；Phase 5 只保留"APM 移到 CPU"这一个研究问题，且只在 Phase 2/3 冻结 G-BEST 之后开始。依据见 [NPU_INVESTMENT](performance/NPU_INVESTMENT.md)。

对 §4 性能目标的口径补充（验收按此执行）：

| 指标 | 目标 | 本轮口径 |
| --- | --- | --- |
| Chat / Agent 每秒输入的平均关键路径服务时间 | ≤650 / ≤850 ms | 排除纯输入等待，保留资源争用，不重复累加重叠区间 |
| Agent 实际发送到 commit | P50 ≤420 ms，P95 ≤680 ms | 开放回放，固定节拍 |
| 最后有效音素结束至有效回答渲染 | P95 ≤1500 ms | 渲染端实测；提交缓冲或推算播放时间不算 |
| 视觉变化至包含正确新信息的语音渲染 | P95 ≤1800 ms | 需正确识别新信息 |
| 打断至旧回答最后可听样本 | P95 ≤300 ms | 实际输出测量，标注精度 |
| 连续视频对话 | 30 分钟单一会话，队列无持续增长，丢弃 / 重复 / 欠载 / 崩溃均为 0 | 按首尾窗口比较积压斜率 |
| 指定工具调用 | 100% | 名称、参数、顺序、ACK 逐条，漏调与多调均失败 |
| 组件挑战 | Decode >75 tok/s，81 token Prefill <210 ms，MoE 专家矩阵 ≤基线 25% | 同构建 llama-bench 与真实 O5 交叉验证 |

**稳定与实时分开判定**：稳定但未达 1 秒节拍时如实记录差距，再验证 CPU 增量；基线不可复现时先解决阻塞，不以混合路径替代纯 GPU 结论。只得到部分改善时写 PARTIAL_IMPROVEMENT。
