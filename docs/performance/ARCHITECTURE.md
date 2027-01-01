# ARCHITECTURE · 当前链路与异构目标架构

状态：2027-01-02 Phase 0。本文件记录"现在是什么"（有证据）与"目标是什么"（待实验）；所有目标数字都要在 [ABLATION_STUDY](ABLATION_STUDY.md) 中实测后才算数。

## 1. 现有链路（用户实际使用）

```
麦克风/画面 ──► 客户端                     桥接层（上游 CPM-o-Desktop v0.2.75）                 引擎
  Chrome admin-web ─┐                       packages/core o5-adapter                       OpenBMB/llama.cpp-omni de250a94
  WinForms 原生客户端 ┴─ ws://127.0.0.1:46300/ws/interaction ──► UnitFramer(1 s 单元, 每单元 1 帧)
                                                                   AckQueue(FC: one-in-flight; plain: 旁路)
                                                                   buildInit(fc, mediaMode) ──► semantic-v5 codec
                                                                                        │ ws://127.0.0.1:8066/v1/realtime
                                                                                        ▼
                                                                              admin-server o55/gateway.ts prepareInit
                                                                                        │ ws://127.0.0.1:19095/backend
                                                                                        ▼
                                                                   llama-omni-server（HIP, gfx1151）
                                                                   APM(audio) ∥ VPM(vision) → 融合预填充 → 解码 → TTS Talker → Token2Wav → PCM 24 kHz
                                                                                        │ response.spoken.delta(.audio) / response.unit.committed / metrics / tool_call.done
                                                                                        ▼
                                                                   客户端播放（Chrome WebAudio / WinMM waveOut）
```

证据与事实：

- 引擎参数 `-ngl 99 -c 16384 -b 2048 -ub 512`；上下文 16K；静音会话每秒 ≈26 token，约 10 分钟触发 `context_full`。
- 视频：浏览器 1 fps 抓帧，`UnitFramer` 每单元恰附一帧（最后一张；无帧附 1×1 黑帧）；引擎 `input_mode:omni` 要求每单元恰一帧。视觉编码走 `vision_image_packed_encode`（packed attention）。
- 音频：PCM16 16 kHz，恰 16000 样本 = 1 单元；浏览器上行块 2048 样本（128 ms）。
- 工具双工（fc=true）：`AckQueue` 默认 one-in-flight，首个 ACK 后队列上限 `MAX_QUEUED_UNITS=2`，满则丢最旧并记 `unit_dropped`。8060S 现状每单元 1.6–1.9 s > 1 s 节拍，必然溢出（M01 smoke：19 单元只到 13）。
- 普通双工（fc=false）：`AckQueue.bypassed`，每单元即时发送；引擎内部排队，延迟累积但不丢。
- 引擎侧 FC 事件由单独写线程的 `FcOutboundQueue` 发出；plain 模式音频增量回显 `input_id/unit_index`，每轮 `response.done`。
- 运行库：R1（exe 旁同 SDK 的 `amdhip64_7`/`rocm_kpack`/`amd_comgr`，rocBLAS/hipBLAS 留在 SDK 目录以找到 `rocblas/library/*_lazy_gfx1151.dat`）。

## 2. 当前性能形态（E000 op-trace，单样本，需 M02 复测）

| 阶段 | GPU 时间 | 归因 |
| --- | --- | --- |
| 每单元 APM | ≈140 ms | whisper 类编码器 + 投影 |
| 每单元 VPM | ≈315 ms | 27 层 ViT + merger，与 APM 并行 |
| 81 token 融合预填充 | ≈1027 ms | `MUL_MAT_ID` ≈700 ms（256 专家 top-8，每专家 ≈2.5 token，MMQ 空 tile 浪费） |
| 解码 | ≈85 ms/步 | ≈931 kernel 发射；MoE 仅 ≈8 ms；图回放 + 每单元 eager 步 + 重捕获 ≈140 ms |
| TTS Talker | ≈834 ms | 3 spoken token；Token2Wav 另计 |
| 冷启动 | ≈36 s | 20.3 GiB 同步 H2D ≈0.72 GB/s（主机侧） |

## 3. 目标异构架构（候选，以实验为准）

| 设备 | 承担 | 依据 |
| --- | --- | --- |
| CPU（16C/32T, AVX-512） | 采集/预处理、APM 候选（OpenVINO/ORT/GGML）、工具执行、调度、WASAPI 播放 | 与 GPU 并行不争显存带宽 |
| NPU（XDNA 2, 50 TOPS） | VPM 视觉塔 + merger + projector（输出 2048 维 embedding）、可选 Token2Wav 子图 | FastFlowLM 已有同架构 `minicpmv4_7_vision` 的 NPU 实现（见 research） |
| GPU（8060S） | 35B-A3B 主模型、融合预填充、解码、TTS Talker、KV | 权重常驻统一内存 |

流水线：帧 k 到达 → 预处理 → NPU 编码；CPU 同时处理已采集音频块；GPU 继续上一单元的解码/TTS；按时间戳与 input_id 对齐后进入融合预填充。首版 NPU 用独立常驻进程 + 共享内存 + 环形缓冲（避免 ROCm 与 Ryzen AI DLL 冲突），后续再评估进程内集成。

## 4. 关键设计约束

- 统一内存 ≠ 零拷贝：每次搬运要计数（HIP 事件 / ETW / 进程计数器）。
- 三设备共享内存带宽与功耗预算：CPU+NPU+GPU 同时高负载的组合必须逐项实测（Phase 6）。
- 不得读取未来输入、不得复用过期视觉 embedding、不得错配音视频时间；打断后旧输出不得回灌播放队列。
- Windows 上 ROCm profiler 能力受限：GPU 时间用 HIP 事件；外部调试器使 GPU 阶段慢 ≈7×，计时不带调试器。
- 所有 GPU 优化必须可按 LLM / TTS / VPM / APM / Token2Wav 分别开关（历史：全局 `GGML_CUDA_GRAPH_OPT=1` 让 TTS 慢 3×）。
