# NPU_OPTIMIZATION · XDNA 2 NPU 路线

状态：**NOT_TESTED**（Phase 4 待开始）。调研依据 [research/FASTFLOWLM_VISION_NPU.md](../../perf/m02/research/FASTFLOWLM_VISION_NPU.md)、[research/CPU_NPU_STACK.md](../../perf/m02/research/CPU_NPU_STACK.md)。

## 0. 本机 NPU 栈现状（2026-01-02 实测）

- NPU Compute Accelerator Device（PCI 1022:17F0）驱动 **32.0.20102.3930**（2026-05-07）；System32 `xrt_coreutil.dll 32.0.20102.3931`。
- Ryzen AI Software **1.7.1** 已安装：wheels 全为 cp312（`onnxruntime_vitisai 1.23.3`、`onnxruntime_providers_ryzenai 0.11.1`、`amd_quark 0.11rc1`、`aianalyzer`、`vaitrace`、`voe`、`vaie_overlay`），附 `quicktest/test_model.onnx`。系统 Python 3.13 不能装这些 wheel → 需要项目私有 Python 3.12 环境。
- Windows 自带 `WindowsWorkload.EP.AMD.VitisAI.1.8` / `WinML.AMD.NPU.EP` 包；`WorkloadsSessionHost.exe` 会周期性使用 NPU（采集时见到一个 compute 引擎 ≈65%），NPU 计时必须记录该进程占用。
- FastFlowLM 要求 NPU 驱动 ≥ 32.0.203.311，本机 32.0.20102.3930 **更旧**；按要求不擅自升级驱动 → N01 的 xclbin/驱动匹配是第一个要验证的风险。N02（VitisAI EP）走已安装的 1.7.1 栈，当前驱动即可。

## 1. 视觉结构核对（已核实）

MiniCPM-V 4.7 35B-A3B 与 MiniCPM-o 5.5 的 vision 字段**完全一致**：27 层、hidden 1152、16 头、patch 14、intermediate 4304、insert layer 6、downsample 16x、LLM hidden 2048。差异只在 vocab（248144 vs 248168，audio token）与 O5 独有的 audio/TTS/双工字段。FastFlowLM `out_hidden_size` 默认仍是遗留的 1024（`vision_model_def.hpp:129`），独立复用必须显式写 2048 并校验。

## 2. 路线

| 路线 | 内容 | 判定 |
| --- | --- | --- |
| N01 FastFlowLM 原生 NPU 视觉塔复用 | `image_module::encode(patch 像素 fp32 [Σh*w][588] + view grid) → fp32 [Σtokens][2048]`；无 LLM 状态依赖；仓库自带单体验证器 `tools/verify_minicpm_v_moe_vision.cpp`；MIT（含 xclbin） | 工程可行（中等工作量）。工作量：GGUF F16（q/k/v 分离、ffn up/down 互换）→ BF16 safetensors（融合 `attn.qkv`）；3 个 NPU2 vision xclbin 与驱动匹配；NPU host 基础设施移植（MSVC/AVX-512/OpenMP/C++20）。吞吐参考：720p 帧 warm ≈1.1 s（7104 patches/444 行），O5 448 tile（1024 patches → 64 行）须实测 |
| N02 ONNX + VitisAIExecutionProvider | 复用 `convert_o5_vit_coreml.py`（de250a94 存在）的 GGUF 读取与 PyTorch 结构 → ONNX external data → 三方参考（GGUF HIP / PyTorch FP32 / ORT CPU）→ VitisAI EP 编译执行；BF16 优先，INT8/混合其次；448×448 起步 | 本机栈齐备，首选先做 PoC |
| N03 NPU 音频编码 APM | 若 VPM 收益不足，验证 NPU 是否适合 APM；参考 amd/whisper.cpp NPU 路径；保留 O5 流式语义（禁止用 Whisper ASR 文本替代 embedding） | 待 N02 结论 |
| N04 NPU Token2Wav 子图 | DiT 等静态子图；参考 `convert_o5_dit_coreml.py`；NPU 不同时跑多个大模型 | 待剖析 |

## 3. N01 的价值判断（先验）

NPU 塔单帧成本 ≈1.1 s@720p；GPU VPM ≈315 ms/单元（E000）。NPU 路线**不是**为了单帧更快，而是把 VPM 从 GPU 挪走，让 GPU 在同一单元内专心做融合预填充/解码（并行度）。若 NPU 单 tile 成本 ≥ GPU，收益只体现在 GPU 侧被释放的时间，须用 H 组消融（N1 vs G-BEST）量化。

## 4. 工程要求（N02 PoC 顺序）

1. 私有 Python 3.12 venv（`.local/m02/venv-npu`），从 `C:\Program Files\RyzenAI\1.7.1` 的 wheel 安装 ORT 1.23.3 + VitisAI EP + Quark；运行官方 `quicktest.py` 确认 EP 可用。
2. 记录：编译耗时（首次 vs 缓存）、算子归属（NPU/CPU 回退）、回退耗时、NPU 执行时间、Host↔NPU 与 NPU↔GPU 传输、端到端视觉编码时间、对 GPU 主模型并发的影响（`XLNX_ONNX_EP_REPORT_FILE`、AI Analyzer）。
3. 首版集成：独立常驻 NPU 进程 + 共享内存 + 环形缓冲；不逐帧重建 Session。
4. 正确性：同像素/同 patch 排布/同位置索引/同 token 数量与顺序；中间层对齐；最终 embedding Cosine、Relative L2、Max Abs；真实视觉问答准确率。**冻结质量容差后再比较性能。**
5. 不为提速裁剪画面、降低视觉输入或改变 token 数。

## 5. 结果

### 5.1 NPU 可用性实证（2026-01-02，PASS）

- 私有 Python 3.12.16 venv（`.local/m02/venv-npu`）从 `C:\Program Files\RyzenAI\1.7.1` 本地 wheel 安装 `onnxruntime_vitisai 1.23.3.dev20260320`、`onnxruntime_providers_ryzenai 0.11.1`、`voe 1.7.1` 等，`ort.get_available_providers()` = `['VitisAIExecutionProvider','DmlExecutionProvider','CPUExecutionProvider']`。零下载、零系统改动。
- 官方 `quicktest.py`：`Detected NPU type: STX` → `Test Finished`（现有驱动 32.0.20102.3930 即可，不需要升级）。
- **算子归属证据**（[evidence/npu/ryzenai-1.7.1-quicktest-ep-check.json](../../perf/m02/evidence/npu/ryzenai-1.7.1-quicktest-ep-check.json)，`XLNX_ONNX_EP_REPORT_FILE` 分区报告）：Ryzen AI 的 `test_model.onnx` 400 个节点 → **NPU 398**、`VITIS_EP_CPU` 2（输入 QuantizeLinear、输出 DequantizeLinear）；首次会话创建（编译）38.7 s，运行 3.0–4.6 ms。这是 Ryzen AI 的测试模型，不是 MiniCPM-o；它证明的是"EP 在本机把算子放到 NPU 执行"的链路可用。
- 坑：EP 用 `std::ofstream` 写缓存/报告，`cache_dir` 与 `XLNX_ONNX_EP_REPORT_FILE` 必须是绝对 Windows 路径；`RYZEN_AI_INSTALLATION_PATH` 与 `PATH` 前置 `deployment`、`xrt` 目录。工具：[perf/m02/npu/ep_check.py](../../perf/m02/npu/ep_check.py)。

### 5.2 后续（NOT_TESTED）

N02：O5 ViT（`convert_o5_vit_coreml.py` 结构）→ ONNX external data → 三方参考 → VitisAI EP 编译（记录编译耗时、NPU/CPU 归属、回退耗时、端到端时间、与 GPU 并发影响）。N01：FastFlowLM 视觉塔（xclbin 与本机驱动的匹配待验证）。每条进入账本；本文只保留采纳/否决摘要（收益毫秒、质量容差、证据路径）。
