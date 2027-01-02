# M02 调研：OpenVINO CPU 路径 + Ryzen AI / VitisAI EP（NPU2）软件栈

- 调研对象：AMD Ryzen AI Max+ 395（Strix Halo, Zen 5 16C/32T）、Radeon 8060S、XDNA 2 NPU（PCI `VEN_1022 DEV_17F0`，驱动 32.0.20102.3930 / 2026-05-07）
- 本机环境（2027-01-02 记录）：Windows 11 Home 10.0.26300（VBS 开启）、Python 3.13.13、GPU 路径为 ROCm 10.2 HIP（不得扰动）
- 抓取日期：除特别标注外全部来源抓取于 2027-01-02

---

## 1. 结论摘要

1. **OpenVINO-on-Ryzen 可行但官方不支持**：官方支持矩阵 CPU 一栏全部为 Intel 型号（另有 ARM）；Intel 官方答复"AMD Ryzen* CPUs are not validated or supported"。社区与 GitHub 证据表明 CPU 插件在 AMD Zen 4/Zen 5 上能跑（官方维护者在 issue 23043 直接回答"Yes"），但存在 JIT 派发 bug 的前科（issue 35943：AMD EPYC Zen 4 在 2025.3.0–2026.1.0 出现 SIGFPE 回归）。判定：**可作为审计/基线路径使用，必须逐版本实测并留失败记录，不承诺稳定**。
2. **本机 ISA 预期**：Strix Halo 的 Zen 5 为全 512-bit AVX-512 数据通路，含 AVX512-F/BW/DQ/VL、AVX512-VNNI、AVX512-BF16（InstLatx64 CPUID dump），**无 AVX512-FP16（Zen 6 才加入）、无 AMX**。oneDNN 预计选中 `AVX512_CORE_BF16`；BF16 自动启用与否需用 `query_model`/性能计数器实测确认。
3. **Ryzen AI Software**：当前版本 1.9.0（2026-10-31），支持硬件列表明确包含 **Strix Halo**（即 Ryzen AI Max 300 系列），本机 NPU2/XDNA 2 在支持范围内。VitisAI EP 支持 BF16（Transformer/LMM 默认）与 INT8（CNN），LLM 走 OGA（v0.9.2 起），并有 Hybrid NPU+iGPU 模式。
4. **与本机现状的差距**：(a) 本机未装 Ryzen AI Software；(b) VitisAI EP **没有公开 PyPI wheel**（`onnxruntime-vitisai`、`ryzenai-neo` 在 PyPI 均为 404，已实测验证），只能走 MSI 安装器（自带独立 venv）或 NuGet 包 `RyzenAI_Deployment.1.9.0.nupkg`，两者都不动系统驱动，满足"项目私有环境"约束，但安装动作需用户确认；(c) NPU 驱动版本号体系无法与文档要求直接比较（本机 32.0.20102.3930 vs 文档示例 32.0.201.448 / FastFlowLM 要求 32.0.203.311+）——**未核实，需装完后用 quicktest 实测**，且按任务约束不升级驱动。
5. **音频编码器（APM）上 NPU 的现成参考是 whisper.cpp**：AMD fork 将 Whisper encoder 完全 offload 到 NPU（`-DWHISPER_VITISAI=1` + 预编译 `.rai` 缓存，驱动 .280+），证明"onnx encoder → VitisAI EP 编译 → NPU"路径在 XDNA 2 上可行。
6. **模型 zoo 现状**：Ryzen AI OGA flow 1.9.0 的 VLM 条目为 Qwen3-VL-4B / VideoChat-Flash / Gemma-3-4b，**没有 MiniCPM-V/MiniCPM-o 条目**；MiniCPM-o 的视觉/音频编码器上 NPU 需自建编译链。
7. **备选 CPU 路径**（ORT MLAS、GGML/llama.cpp CPU）均按 CPUID 运行时派发、vendor 中立，Zen 5 全带宽 AVX-512 可用，风险低，可与 OpenVINO 互为对照。

---

## 2. A. OpenVINO（CPU 插件跑在 AMD Ryzen 上）

### 2.1 版本与安装包

| 项目 | 值 | 来源 |
|---|---|---|
| 最新 release | **2026.5.1**（2026-12-09 发布） | GitHub releases `openvinotoolkit/openvino` |
| Python 包 | `openvino==2026.5.1`，win_amd64 wheel 约 **87.6 MB**，`Requires Python >=3.11`（3.11–3.15，含 free-threading 变体） | PyPI project 页 |
| 生态包 | `openvino-genai==2026.5.1.0`（win wheel 4.6 MB）、`openvino-tokenizers==2026.5.1.0`（1.6 MB），均 `>=3.11` | PyPI |
| 量化工具 | `nncf==3.5.0` | PyPI / NNCF README |
| 本机兼容性 | 本机 Python 3.13.13 → 兼容（`>=3.11`） | 本机记录 |

2026.5.1 release note 摘要（原文片段）：新增 CPU/GPU 上 DFlash 2 speculative decoding；修复 NPU 上若干模型精度问题。完整 release notes：https://docs.openvino.ai/2026/about-openvino/release-notes-openvino.html

### 2.2 官方支持矩阵原文（Intel-only 的直接证据）

来自 `docs/articles_en/about-openvino/release-notes-openvino/system-requirements.rst`（master，2027-01-02 抓取）：

> **CPU / Supported Hardware**
> - Intel® Core™ Ultra Series 1, Series 2 and Series 3
> - Intel® Xeon® 6 processor
> - Intel Atom® Processor X Series
> - Intel Atom® processor with Intel® SSE4.2 support
> - Intel® Pentium® processor N4200/5, N3350/5, N3450/5 with Intel® HD Graphics
> - 6th - 14th generation Intel® Core™ processors
> - 1st - 5th generation Intel® Xeon® Scalable Processors
> - ARM CPUs with armv7a and higher, ARM64 CPUs with arm64-v8a and higher, Apple® Mac with Apple silicon

CPU 插件文档（2026 docs，cpu-device.html）原文：

> "It enables high-performance inference of neural networks on Intel® x86-64 and Arm® CPUs."

Intel 官方支持文章《Unable to Run OpenVINO™ Inference on AMD Ryzen* CPU》原文：

> "Intel® Distribution of OpenVINO™ toolkit is officially supported on Intel® hardware platforms."
> "**AMD Ryzen* CPUs are not validated or supported.**"
> "Running OpenVINO™ inference on unsupported hardware is not recommended, and behavior may vary depending on system configuration."

openvinotoolkit 维护者在 issue 35943 的补充答复：

> "Please note that AMD EPYC processors are not officially supported by OpenVINO. While OpenVINO is designed primarily for Intel architectures, some AMD processors may work in certain configurations, but they are not part of our validated and supported hardware list."

### 2.3 AMD 上能跑的证据（社区 + GitHub）

- **issue 23043 "Can OpenVINO run on AMD CPU？"**（closed）：维护者 ilya-lavrenov 回复 "Yes"，rkazants 给出 CPU 插件文档链接。
- **issue 35943 "[Bug]: Fatal SIGFPE in `compile_model` on AMD EPYC 9454 (Zen 4)"**：报告人在 Zen 4（AVX-512 有、`avx512_bf16` 无）上 2025.0/2025.2 正常、2025.3.0–2026.1.0 触发 SIGFPE；明确指出 OpenVINO CPU 插件**自带独立于 oneDNN 的 JIT 与 CPUID 检测**，`DNNL_MAX_CPU_ISA=AVX2` 不影响插件自身内核。该 issue 已 closed，未见公开的修复 commit。
- 社区案例：hyscaler 教程在 AMD Ryzen 服务器上成功跑 OpenVINO CPU 推理；Reddit r/computervision 同类讨论结论一致（能跑、无官方支持）。
- **判定**：Zen 5 上跑 2026.5.1 属"可行但 unvalidated"，每一步必须留成功/失败次数；遇到 SIGILL/SIGFPE 类崩溃时的第一排查项就是 JIT ISA 派发。

### 2.4 ISA 派发（oneDNN 在 Zen 5 上选什么）

- oneDNN 用 JIT + CPUID 检测自动选最优内核（原文："uses JIT code generation to implement most of its functionality and will choose the best code based on detected processor features"），不检查 vendor。可运行的 ISA 档位：`AVX2`、`AVX2_VNNI`、`AVX512_CORE`、`AVX512_CORE_VNNI`、`AVX512_CORE_BF16`、`AVX10_1_512`（别名 `AVX512_CORE_FP16`）、`AVX10_1_512_AMX`、`AVX2_VNNI_2`、`AVX10_2`、`AVX10_2_ACE` 等。
- Zen 5（Strix Halo）具备：AVX512-F/CD/BW/DQ/VL、VBMI/VBMI2、VNNI、BF16（`vdpbf16ps`）；**无** AVX512-FP16（InstLatx64：FP16 属 Zen 6）、无 AMX。因此预期 oneDNN 档位为 **`AVX512_CORE_BF16`**（若有 FP16 才会升到 `AVX10_1_512`，Zen 5 不会）。`AVX512_CORE_AMX`（INT8 最优档）不可达，INT8 走 `AVX512_CORE_VNNI`。
- 环境变量 `ONEDNN_MAX_CPU_ISA` 可封顶 ISA（如 `AVX512_CORE_VNNI`、`AVX2`）用于对照实验（dev_guide_cpu_dispatcher_control.html；构建选项 `ONEDNN_ENABLE_MAX_CPU_ISA` 默认 ON）。**注意**：它只管 oneDNN，OpenVINO 插件自有 JIT 不受其控制（issue 35943 实证）。要强制 OpenVINO 插件退回 AVX2 只能源码编译 `ENABLE_AVX512F=OFF`（官方 issue 8191 中给出的方法），不建议为审计做源码定制。
- **未核实项**：Strix Halo 本机 CPUID 需复核（Sysinternals Coreinfo 或 InstLatx64 cpuid 工具）；`AVX512-BF16` 在移动 Strix 上以 InstLatx64 dump（CPUID `0x00B70F00`）为依据。
- 附带风险：AMD Zen 5 RDSEED erratum（AMD-SB-7055）——对 OpenVINO 推理路径的实际影响**未核实**。

### 2.5 精度与算子支持（CPU 插件）

CPU device 文档（2026）：

- 浮点：FP32、FP16（x86-64 + Arm）、**BF16 与 MXFP4（仅 x86-64）**，默认 f32；"bf16/f16 are used automatically on capable hardware"。**LLM 精度警告原文**："The bf16 floating-point precision may affect inference accuracy in LLM models."（审计时要同时测 f32 与 bf16 hint）
- 量化：INT8/uINT8/uINT1（仅 x86-64，经 FakeQuantize/QDQ 表示）；稀疏权重解压需 AMX（Intel 专属，本机不可用）。
- 动态形状完整支持（rank 不可变）；多流、AUTO 多设备、模型缓存（`ov::cache_dir`）、有状态模型均支持。
- 算子内核：`src/plugins/intel_cpu/src/nodes/` 下有 `conv.cpp`（Conv1D/Conv2D 同族）、`deconv.cpp`、`fullyconnected.cpp`、`matmul.cpp`、`gathermatmul.cpp`、`grouped_matmul.cpp`、`eltwise.cpp`（GELU/SiLU 由激活组合并融合进 eltwise）、`normalize.cpp`（LayerNorm/NormalizeL2）、`rms_norm.cpp`、`softmax.cpp`/`log_softmax.cpp`、`fake_quantize.cpp` 等——**Conv、LayerNorm、RMSNorm、attention 基元（MHA/SDPA 走 snippets/MHA 内核）、GELU/SiLU 均有专门内核**，覆盖 MiniCPM-o 视觉塔（Conv + ViT + GELU/SiLU + LayerNorm）的全部主算子。目录列表见仓库 `src/plugins/intel_cpu/src/nodes`（2027-01-02 抓取）。
- NNCF：README 关键特性表（原文）——Post-Training Quantization 对 **OpenVINO backend: Supported**，Weights Compression（OpenVINO/PyTorch/ONNX）Supported。即 NNCF 的 PTQ 产出 OpenVINO IR/QDQ 模型，其推理端就是 OpenVINO Runtime——**量化模型能否跑在 AMD CPU 上，等价于 2.3 节的结论：能跑、unvalidated**。NNCF 部分功能（如 PTQ 的某些 target 校验、AWQ/ScaleEstimation 在 Intel GPU/NPU 上的调优）面向 Intel 硬件，量化统计本身在 CPU 上进行，无 Intel 硬件依赖；若遇显式 vendor 断言则回退纯 weights-compression（INT8/INT4 权重压 + f32 激活）。

### 2.6 Python 审计脚本（本机可直接复跑的探测 + 基线）

API 名称均已对照源码/文档核实：`core.query_model()`（见 `src/bindings/python/tests/test_runtime/test_core.py:356`）；性能计数用 `infer_request.get_performance_counts()` + `{"PERF_COUNT": "YES"}`；只读属性 `ov::device::full_name` 对应 `core.get_property("CPU", "FULL_DEVICE_NAME")`。

审计片段（字符串属性键为主，跨版本最稳；API 名称已对照源码核实：`query_model` 见 `src/bindings/python/tests/test_runtime/test_core.py:356`，性能计数 `infer_request.get_performance_counts()` + `{"PERF_COUNT": "YES"}`，`FULL_DEVICE_NAME` 对应只读属性 `ov::device::full_name`）：

```python
import openvino as ov, numpy as np, os
from collections import Counter

core = ov.Core()
print("devices:", core.get_available_devices())            # 预期: ['CPU']
print("full name:", core.get_property("CPU", "FULL_DEVICE_NAME"))
print("supported props:", core.get_property("CPU", "SUPPORTED_PROPERTIES"))

model = core.read_model("model.xml")
print("placement:", Counter(map(str, core.query_model(model, "CPU").values())).most_common(8))

compiled = core.compile_model(model, "CPU", {
    "PERFORMANCE_HINT": "LATENCY",
    "NUM_STREAMS": "1",
    "INFERENCE_NUM_THREADS": "16",
    "CACHE_DIR": os.path.abspath("ov_cache"),
    "PERF_COUNT": "YES",
})
ir = compiled.create_infer_request()
feed = {compiled.input(0): np.zeros(compiled.input(0).shape, dtype=np.float32)}
ir.infer(feed)
for node, p in ir.get_performance_counts().items():
    print(p.status, p.real_time, node)     # OPTIMIZED_OUT / EXECUTED + 耗时
```

说明：
- `query_model` 在 2026 仍按 `core.query_model(model, "CPU")` 调用，返回 `节点名 -> 执行单元` 字典。
- `ov::affinity`（per-request 线程绑定）未出现在 2026 CPU 文档的属性列表中；官方主推 `ov::hint::scheduling_core_type`、`ov::hint::enable_hyper_threading`、`ov::hint::enable_cpu_pinning`。审计脚本建议记录 `SUPPORTED_PROPERTIES` 全表而非假设某属性存在。
- 若需对比"封顶 ISA"，跑前设环境变量 `ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI`（或 `AVX2`）再启动 Python；OpenVINO 插件自有内核不受其影响，结论只对 oneDNN 路径的内核成立。

---

## 3. B. Ryzen AI Software 1.9.0 + ONNX Runtime VitisAIExecutionProvider（NPU2）

### 3.1 版本与硬件支持

- 当前 release：**v1.9.0**（2026-10-31，repo `amd/RyzenAI-SW`）。Release note：LLM context length 超过旧版 4K/16K 限制；新模型 Gemma-4-E2B/E4B、Hy-MT2-1.8B；功能级支持 Phi-4-14B、Qwen3.5-9B、Granite-4.1-8B、Gemma-4-12B；Qwen 系列 Dynamic LoRA；CNN/Transformer 修复。
- 支持的 silicon（relnotes.html 原文）："AMD processors codenamed **Phoenix, Hawk Point, Strix, Strix Halo**, Krackan Point and Gorgon Point"；series 含 "Ryzen AI 300 Series, Ryzen AI PRO Series, **Ryzen AI Max 300 Series**" 与 Ryzen AI 400 series → **本机 Ryzen AI Max+ 395（Strix Halo）在支持范围内**。
- LLM 软件栈：Lemonade / OGA（onnxruntime-genai）/ llama.cpp 三层；执行模式 NPU-Only（OGA）与 **Hybrid（动态 NPU+iGPU 分区）**（llm/overview.html）。
- OGA 版本：release notes 记载 "OGA version has been updated to v0.9.2 (Ryzen AI 1.6)"；1.9 的 OGA 具体版本号**未核实**（需装完 freeze 确认）。
- OS 前提（inst.html）：Windows 11 build ≥ 26100（本机 26300 满足）、cmake ≥ 3.26、带 venv 的 Python 在系统 PATH。

### 3.2 NPU 驱动要求（对照本机）

| 出处 | 要求 | 本机 | 比较 |
|---|---|---|---|
| inst.html（1.9.0 安装页）示例 | "NPU driver (Version:32.0.201.448, Date:10/3/2026)" | 32.0.20102.3930（2026-05-07, oem85.inf） | 编号体系不同，无法直接比较 |
| whisper.cpp AMD fork | NPU driver **.280 or newer**（NPU_RAI1.5_280_WHQL，Ryzen AI 1.5 时代 WHQL） | 同上 | 本机驱动日期 2026-05-07 晚于 1.5 时代（2025），大概率满足 |
| FastFlowLM（Windows 安装页） | **32.0.203.311 or later** | 同上 | **未核实**：`32.0.20102.3930` 与 `32.0.203.311` 第三段位数不同，疑为不同命名规则（20102 vs 203），需装 Ryzen AI SW 后以 quicktest / xrt 工具实测为准 |

**约束落实**：按任务要求不升级任何驱动。若 quicktest 失败且原因指向驱动，阻塞上报，不自行改驱动。

### 3.3 VitisAIExecutionProvider 选项（provider_options，官方表）

来源：modelrun.html（Ryzen AI 1.9.0 文档，2027-01-02 抓取）。

| 选项 | 含义 | 默认 |
|---|---|---|
| `config_file` | BF16 编译所需 JSON 配置 | 无 |
| `target` | INT8 后端：`X2`（默认，STX/KRK+，即含 Strix Halo）/ `X1`（legacy，PHX/HPT 需要） | `X2` |
| `xclbin` | 仅 INT8 CNN 在 PHX/HPT 需要（4x4.xclbin）；Strix Halo 不需要 | 无 |
| `encryption_key` | "256-bit key for encrypting EP context model"（64 hex 字符） | 无 |
| `opt_level` | 仅 INT8 编译优化等级：0/1/2/3/65536（最大，实验性） | 0 |
| `cache_dir` | VitisAI 缓存目录 | `C:\temp\%USERNAME%\vaip\.cache` |
| `cache_key` | 缓存子目录（默认模型 MD5） | MD5 |
| `enable_cache_file_io_in_mem` | 1 = 编译产物驻留内存（仅 INT8）；0 = 落盘（生成报告必须设 0） | 1 |
| `ai_analyzer_visualization` | "Enable compile-time analysis data"（分区/融合图） | False |
| `ai_analyzer_profiling` | "Enable inference-time analysis data" | False |
| ~~`log_level`~~ | 已弃用，改用 `sess_options.log_severity_level`（0–4，默认 2） | — |

说明：本任务的提问清单中的 `performance_profile`、`enable_xtreml Optim`、`target_option` 等选项**未出现在 1.9.0 的 modelrun.html 选项表中**；`target`（不是 `target_option`）是现行名称。早期（onnxruntime.ai 的 Vitis-AI-ExecutionProvider 页）的 `performance_profile` 等属旧版/嵌入式变体配置，勿与本版混用。`ai_analyzer_*` 与 `XLNX_ONNX_EP_REPORT_FILE` 见下。

标准用法（文档示例原样）：

```python
import os, onnxruntime

vai_ep_options = {
    'cache_dir': str(cache_dir),
    'cache_key': 'resnet_trained_for_cifar10',
    'enable_cache_file_io_in_mem': '0',
    'target': 'X2'
}
session = onnxruntime.InferenceSession(
    "resnet50_int8.onnx",
    providers=['VitisAIExecutionProvider'],
    provider_options=[vai_ep_options]
)
```

### 3.4 分区报告（NPU vs CPU fallback）

文档原文要点：图切分"fully automated by the VAI EP and is totally transparent to the end-user"——NPU 可承载的子图上 NPU，其余回落 CPU。生成逐算子落点报告：

1. provider option `enable_cache_file_io_in_mem` 设 `0`；
2. 设环境变量：`set XLNX_ONNX_EP_REPORT_FILE=vitisai_ep_report.json`；
3. 跑一次推理后，JSON 报告落在 `cache_dir`，含总节点数、算子类型、**哪些节点/算子跑在 NPU、哪些回落 CPU**及逐节点输入输出统计；取消即 unset。

命令行确认 NPU 真正执行（inst.html 建议）：`session_options.log_severity_level = 0` 打开 ORT 详细日志，`findstr /i "Vitis | NPU | Test"`，成功标志形如 "NPU 398" 与 "Actually running on NPU 1"。

### 3.5 AMD AI Analyzer（Windows）

- 作用：模型编译/推理在 CPU+NPU 上的分区/映射分析 + 推理性能剖析。**本版仅支持 BF16 模型，INT8 分析尚不支持**（官方页面明确）。
- 安装：随安装器自带，或手动 `python -m pip install %RYZEN_AI_INSTALLATION_PATH%\aianalyzer-<version>.whl`。
- 开启：provider options `'ai_analyzer_profiling': True`（推理剖析产物）、`'ai_analyzer_visualization': True`（分区与融合产物）；可叠加原生 `sess_options.enable_profiling = True` 分析 CPU 侧。
- 查看：命令行 `aianalyzer <logdir> [--bind --port --no-browser --token]`，本地 Web GUI 默认 `localhost:8000`。三个视图：**PARTITIONING**（算子→CPU/NPU 指派、GOP offload、"CPU Because"表）、**NPU INSIGHTS**（lowered 原图/融合后图、Failsafe CPU moves）、**PERFORMANCE**（逐算子耗时、GOP/MAC 效率、可改时钟频率、时间线导出 SVG）。

### 3.6 量化（AMD Quark for ONNX，NPU2 路径）

model_quantization.html 原文要点：

> "**AMD Quark** is the recommended quantization tool to convert FP32 models to INT8."

- CNN：INT8 或 FP32（FP32 编译期自动转 BF16）。INT8 数据格式：`XINT8`（对称、2 的幂 scale，默认，MinMSE 校准）、`A8W8`、`A16W8`（混合精度选项）。
- Transformer：FP32（编译期自动转 BF16）——**NPU2 上 Transformer/LMM 的主路径是 BF16**，INT8 仅 CNN。这也与 AI Analyzer 只支持 BF16 一致。
- 第三方工具产生的 QDQ 模型仅接受 A8W8 / A16W8 两种格式。
- Quark 配置入口：Python `QuantizationConfig`（`PowerOfTwoMethod.MinMSE`、QInt8/QUInt8、`enable_npu_cnn=True`）与 `get_default_config('XINT8')`；Quark 文档站 quark.docs.amd.com。Quark-onnx 对 ONNX Runtime 的兼容性记载为 1.20.0 / 1.20.1（v1.4 release note）。
- 对 MiniCPM-o 的含义：视觉塔（Conv 为主）可尝试 INT8/XINT8；音频塔（APM，Transformer 型）按 BF16 处理。

### 3.7 模型 zoo / 多模态 on NPU2 现状

- OGA flow 的 VLM 条目（hybrid_oga.html，1.9.0）：
  - **Qwen3-VL-4B-Instruct**（`amd/Qwen3-VL-4B-Instruct_rai_1.9.0_npu`）
  - **VideoChat-Flash-Qwen2_5-7B_InternVideo2-1B**（`amd/Videochat_rai_1.9.0_npu`）
  - **Gemma-3-4b-it**（`amd/gemma-3-4b-npu-basic-text-logit-pruning_rai_1.9.0_npu`）
  - 页面仅泛称支持 "Strix and Krackan Point processors"。
- **没有任何 MiniCPM-V / MiniCPM-o 条目**（`gh api search/code repo:amd/RyzenAI-SW MiniCPM` 结果 0）。含义：MiniCPM-o 的视觉/音频编码器若要上 NPU，须自建 ONNX→VitisAI EP 编译链，并以 Qwen3-VL-4B（ViT encoder 上 NPU）与 whisper encoder 为参照。

### 3.8 whisper.cpp NPU 路径（音频编码器参考实现）

来源：ryzenai.docs.amd.com/en/latest/whisper_cpp.html + `amd/whisper.cpp` fork README（2027-01-02 抓取）。

- 官方文档页只给结论："On AMD's Ryzen™ AI 300 Series ... fully offload the encoder to NPU. This brings significant speedup compared to CPU-only."，仅支持 Windows。
- fork README 技术细节：
  - 驱动：NPU drivers **version .280 or newer**（NPU_RAI1.5_280_WHQL）；
  - 运行库：`flexmlrt1.7.0-win.zip`，解压后 `flexmlrt\setup.bat`；
  - 编译：`cmake -B build -DWHISPER_VITISAI=1`（GGML 后端内置 VitisAI EP）；
  - 模型：Hugging Face collection `amd/ryzen-ai-whisper-npu-optimized-onnx-models` 提供 NPU 优化模型与**预编译 `.rai` 缓存**，命名规则 `<model>-encoder-vitisai.rai` 与 `ggml-<...>.bin` 并放 `models/`；首次运行前只有 CPU 侧缓存开销。
  - 推理照常：`./build/bin/whisper-cli -m models/ggml-small.bin -f samples/jfk.wav`。
- 对 M02 的模板价值：**encoder（Conv+attention 混合）→ ONNX 导出 → VitisAI EP 编译 → NPU 全 offload → 缓存复用**，这一套与 MiniCPM-o 的 APM（音频前端 encoder）结构同构，可作为 APM-on-NPU 的流程蓝本与性能对照。

### 3.9 部署方式与"不碰系统"验证

- **没有公开 PyPI wheel**：`https://pypi.org/pypi/onnxruntime-vitisai/json` 与 `.../ryzenai-neo/json` 均 404（2027-01-02 curl 实测）。`onnxruntime-vitisai` 这个名字只出现在 AMD 内部/embedded 场景（amd/embedded-x86-ai issue #6 提到的同名 wheel，非 PyPI）。
- 官方分发：MSI 安装器（`ryzen-ai-1.9.0-msi.zip`，默认装到 `C:\Program Files\RyzenAI\ryzen-ai-1.9.0\`，**自带独立 Python venv**，激活后设 `RYZEN_AI_INSTALLATION_PATH`）；部署用 NuGet `RyzenAI_Deployment.1.9.0.nupkg`（可解到项目目录，EP DLL 在包内，不写系统目录）。
- 安装后验证（不跑模型也能做的部分）：
  ```python
  import onnxruntime as ort
  print(ort.get_available_providers())
  # 预期: ['VitisAIExecutionProvider', 'CPUExecutionProvider']
  ```
  注意：**必须**是 AMD 安装器 venv 或 NuGet 包里的 onnxruntime（PyPI 官方 wheel 不含 VitisAI EP）。EP 可列出只说明运行时在，"NPU 硬件可用"需 quicktest：
  - `cd %RYZEN_AI_INSTALLATION_PATH%/quicktest && python quicktest.py`（预期输出以 "Test Finished" 结尾）；
  - 任务管理器 → 性能 → NPU 看占用。
- 本机已有 `onnxruntime` 常规 wheel 时**不得混装**：先在独立 venv 中装 AMD 版，避免覆盖（embedded-x86-ai issue #6 即为混装踩坑案例）。

### 3.10 FastFlowLM（简述，另 agent 详查）

- 定位：Ryzen AI 专用 NPU-first 运行时，仅支持 XDNA 2（Ryzen AI 300 / Max 300 / Ryzen AI 400，含 Strix Halo）；Windows 安装为 `flm-setup.msi`，要求 **NPU driver 32.0.203.311 or later**（本机比较未核实，见 3.2）。

---

## 4. C. 备选 CPU 路径

### 4.1 ONNX Runtime CPU EP（MLAS）on Zen 5

- MLAS 内核按运行时 CPUID 派发 AVX2/AVX512/VNNI（不做 vendor 判断；相关 build 侧问题见 issue #24432 与 #24025：AVX-VNNI（VEX 编码）Zen 5 才支持、AVX512-FP16 为 Intel 专属——两者都不影响 Zen 5 上常规 FP32/INT8 路径）。Phoronix 在 Zen 5 上对 ONNX Runtime 的 AVX-512 增益有公开基准（Ryzen 9000 系列，CaffeNet INT8）。
- 线程与自旋控制（官方 threading 文档，配置项名精确）：
  - `sess_options.intra_op_num_threads`：默认 0 = 物理核数（本机 16）；
  - `session.intra_op.allow_spinning`（默认 "1"；"0" 关闭自旋）；
  - `session.intra_op.spin_duration_us`（默认未设；"0" 禁自旋，正值限定自旋窗口）；
  - `session.intra_op.spin_backoff_max`（默认 1；设为 2 的幂如 8 降 CPU/功耗；官方基准 spin_duration_us=1000 + backoff_max=8 最稳）；
  - `session.intra_op_thread_affinities`（自定义绑核字符串，如 `'1;2'`；官方建议默认不绑核）。
- 用途定位：与 OpenVINO 互为交叉验证的第三条 CPU 基线；权重仅支持标准 ONNX 量化格式（QDQ/QOperator）。

### 4.2 GGML CPU 后端（llama.cpp / whisper.cpp 同源）

来源：`ggml-org/llama.cpp` → `ggml/CMakeLists.txt` 与 `ggml/src/ggml-cpu/CMakeLists.txt`、`ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp`（2027-01-02 抓取）。

- 选项默认值：`GGML_NATIVE` 默认 ON（嵌入式除外）；`GGML_AVX2` 随安装器默认（`INS_ENB`）；**`GGML_AVX512` 默认 OFF**；`GGML_AVX_VNNI` OFF；`GGML_AVX512_VBMI/VNNI/BF16` OFF；`GGML_AMX_TILE/INT8/BF16` OFF。
- MSVC（Windows）编译语义：`GGML_AVX512` → `/arch:AVX512`（含 F/CD/BW/DQ/VL），VBMI/VNNI/BF16/AMX 宏由 CMake 手工补定义（`GGML_AVX512_VBMI`、`GGML_AVX512_VNNI`、`GGML_AVX512_BF16`、`GGML_AMX_TILE/INT8/BF16`）；`GGML_NATIVE=ON` 时走 `FindSIMD.cmake` 编译期探测。
- 运行时探测（`cpu-feats.cpp`）：纯 `__cpuid/__cpuidex`，**vendor 中立**；AMX 位在 AMD 上为 0，不会误派发。
- Zen 5 建议：whisper.cpp/llama.cpp 类工具在本机显式 `-DGGML_AVX512=ON`（全带宽 512-bit 收益明确，Phoronix Strix Halo AVX-512 实测强）；AMX 相关选项保持默认 OFF。
- whisper.cpp 另有 `GGML_BLAS=1`（OpenBLAS 加速 encoder）与 OpenVINO 后端（`-DWHISPER_OPENVINO=1`）两条 CPU 加速路线，可用于三方对照。

---

## 5. 安装方案建议（全部项目私有，不触碰系统）

前置事实：OpenVINO 全家桶是纯 pip 安装、零系统改动，可立即执行；Ryzen AI SW 需要 MSI/NUGET 落盘动作（不影响驱动），列在"需确认"。

```bash
# (1) OpenVINO 审计环境（无系统改动，可直接跑）
python -m venv "<工作树>\.local\venvs\ov-audit"
source <工作树>/.local/venvs/ov-audit/Scripts/activate
pip install openvino==2026.5.1 openvino-genai==2026.5.1.0 openvino-tokenizers==2026.5.1.0 nncf==3.5.0
pip install onnxruntime onnx numpy   # ORT 常规 CPU wheel 只用于 C 路径基线，与 AMD venv 完全隔离

# (2) ORT MLAS 基线（可与 (1) 同一 venv）
#     线程实验配置项见 4.1；不改系统任何内容。

# (3) Ryzen AI SW（需用户确认后执行，见下）
#  路线 A（推荐）：MSI 安装器，目标目录改为项目盘符下的私有目录，
#      例如 D:\m02-soft\ryzen-ai-1.9.0\（默认 C:\Program Files\...，可选自定义），
#      自带 venv + EP DLL + AI Analyzer + quicktest，不写系统目录、不动驱动。
#  路线 B：NuGet RyzenAI_Deployment.1.9.0.nupkg 解压到项目私有目录，
#      手动设置 PATH/环境变量（部署导向，缺 AI Analyzer 图形界面）。
#  两者均要求：接受 AMD 下载页 EULA（NPU 驱动页/ryzen-ai-msi 需登录 AMD 账号）。
```

**需要用户确认的事项**：
1. 是否允许从 AMD 下载页（需 AMD 账号登录、接受 EULA）下载并运行 `ryzen-ai-1.9.0-msi.zip` 安装器，装到自定义私有目录；
2. 安装器会不会弹出"建议更新驱动"之类的提示——明确选择跳过，保持 NPU 驱动 32.0.20102.3930 与 GPU ROCm 路径不变；
3. 安装后运行官方 `quicktest.py`（属只读冒烟测试，不涉及摄像头/麦克风/云服务）是否被接受为本任务的实测步骤；
4. OpenVINO venv 直接建（无系统改动），默认视为可执行，仍会先在任务分支上写清操作记录。

---

## 6. 风险与未核实项

| # | 项 | 状态 | 说明 / 下一步 |
|---|---|---|---|
| 1 | NPU 驱动版本是否满足 Ryzen AI 1.9 / FastFlowLM 要求 | **未核实** | 版本号体系不同（32.0.20102.3930 vs 32.0.201.448 / 32.0.203.311）。以安装后 quicktest 实测为准；失败则阻塞上报，不升级驱动 |
| 2 | OpenVINO CPU 插件在本机 Zen 5 的稳定性 | 有前科 | Zen 4 有 SIGFPE 回归（35943，2025.3.0–2026.1.0，closed 无公开修复）。2026.5.1 上必须先跑小模型冒烟 + 崩溃计数 |
| 3 | oneDNN 在本机选中 `AVX512_CORE_BF16` | 推断 | 依据 InstLatx64 CPUID dump（Zen 5 含 BF16、无 FP16）；本机 CPUID 待复核（Coreinfo/InstLatx64 工具） |
| 4 | OpenVINO bf16 hint 在 AMD 上的真实精度/收益 | 未核实 | 官方有 LLM bf16 精度警告；审计需 f32 vs bf16 双跑 |
| 5 | `ONEDNN_MAX_CPU_ISA` 封顶对 OV 插件自研内核无效 | 已证实（35943） | ISA 对照实验只能覆盖 oneDNN 路径内核，报告里要注明 |
| 6 | Ryzen AI 1.9 捆绑的 ONNX Runtime / OGA 具体版本号 | 未核实 | release notes 只给 OGA v0.9.2（1.6 起）；装完 `pip freeze` 后回填 |
| 7 | Ryzen AI MSI 是否强制装到 `C:\Program Files` | 待确认 | 文档写默认路径；安装器支持自定义目录（待安装时确认） |
| 8 | MiniCPM-o encoder 上 NPU2 的可行性 | 无现成条目 | 需自建 ONNX→VitisAI EP 编译；参照 Qwen3-VL-4B 与 whisper `.rai` 流程，工作量大，先做 CPU/OpenVINO 基线 |
| 9 | Zen 5 RDSEED erratum（AMD-SB-7055）对本栈影响 | 未核实 | 未发现受影响组件的公开报告；留观察项 |
| 10 | HF `.rai` 模型与 AMD 下载页需登录 | 已知限制 | 下载动作需用户执行或授权 |

---

## 7. 来源清单（全部抓取于 2027-01-02）

**OpenVINO**
- OpenVINO releases（GitHub API, `repos/openvinotoolkit/openvino/releases`）：2026.5.1 / 2026-12-09 — https://github.com/openvinotoolkit/openvino/releases
- System requirements（docs.openvino.ai 当前版 + master rst 原文）：https://docs.openvino.ai/systemrequirements ；https://github.com/openvinotoolkit/openvino/blob/master/docs/articles_en/about-openvino/release-notes-openvino/system-requirements.rst
- CPU device（2026 docs）：https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html
- Intel 官方《Unable to Run OpenVINO™ Inference on AMD Ryzen* CPU》：https://www.intel.com/content/www/us/en/support/articles/000093369/software/development-software.html
- Issue 23043（AMD CPU 可以跑，维护者答复）：https://github.com/openvinotoolkit/openvino/issues/23043
- Issue 35943（AMD EPYC Zen4 SIGFPE 回归 + DNNL_MAX_CPU_ISA 无效论证）：https://github.com/openvinotoolkit/openvino/issues/35943
- Issue 8191（AVX512 vs AVX2、`ENABLE_AVX512F=OFF` 官方答复）：https://github.com/openvinotoolkit/openvino/issues/8191
- oneDNN CPU dispatcher control（`ONEDNN_MAX_CPU_ISA`、ISA 名单）：https://uxlfoundation.github.io/oneDNN/dev_guide_cpu_dispatcher_control.html
- Strix Halo AVX-512 全带宽（Phoronix）：https://www.phoronix.com/forums/forum/hardware/processors-memory/1549638-avx-512-performance-power-efficiency-shines-with-amd-strix-halo
- Zen 5 CPUID/ISA（InstLatx64；Zen 6 才有 AVX512-FP16 的分析）：https://github.com/InstLatx64/InstLatx64/blob/master/index.htm ；https://instlatx64.github.io/InstLatx64
- AMD-SB-7055（Zen 5 RDSEED）：https://www.amd.com/en/resources/product-security/bulletin/amd-sb-7055.html
- PyPI：https://pypi.org/project/openvino/ ；https://pypi.org/project/openvino-genai/ ；https://pypi.org/project/openvino-tokenizers/ ；https://pypi.org/project/nncf/（版本/大小/Python 要求）
- NNCF README（PTQ backend 支持矩阵原文）：https://github.com/openvinotoolkit/nncf
- OpenVINO CPU 插件内核目录：https://github.com/openvinotoolkit/openvino/tree/master/src/plugins/intel_cpu/src/nodes
- `query_model` 用法源码：https://github.com/openvinotoolkit/openvino/blob/master/src/bindings/python/tests/test_runtime/test_core.py
- 性能计数参考（benchmark_app / `get_performance_counts`）：https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html

**Ryzen AI Software / VitisAI EP**
- Releases（GitHub API, `repos/amd/RyzenAI-SW/releases`）：v1.9.0 / 2026-10-31 — https://github.com/amd/RyzenAI-SW
- Release notes / supported configurations：https://ryzenai.docs.amd.com/en/latest/relnotes.html
- 安装（MSI、驱动示例版本、quicktest、日志确认 NPU）：https://ryzenai.docs.amd.com/en/latest/inst.html
- 模型编译与部署 / VitisAI EP 选项表 / 分区报告（XLNX_ONNX_EP_REPORT_FILE）：https://ryzenai.docs.amd.com/en/latest/modelrun.html
- 模型量化（Quark、XINT8/A8W8/A16W8、BF16 自动转换）：https://ryzenai.docs.amd.com/en/latest/model_quantization.html
- AI Analyzer（选项、GUI、BF16-only 限制）：https://ryzenai.docs.amd.com/en/latest/ai_analyzer.html
- whisper.cpp NPU 官方页：https://ryzenai.docs.amd.com/en/latest/whisper_cpp.html
- amd/whisper.cpp fork README（`.280` 驱动、flexmlrt1.7.0、`-DWHISPER_VITISAI=1`、`.rai` 缓存、HF collection）：https://github.com/amd/whisper.cpp ；https://huggingface.co/collections/amd/ryzen-ai-whisper-npu-optimized-onnx-models
- LLM overview（NPU-Only/Hybrid/GPU-CPU 模式、OGA/llama.cpp 栈）：https://ryzenai.docs.amd.com/en/latest/llm/overview.html
- OGA flow VLM 模型（Qwen3-VL-4B 等，1.9.0）：https://ryzenai.docs.amd.com/en/latest/hybrid_oga.html
- VLM benchmark 示例（RyzenAI-SW 内）：https://github.com/amd/RyzenAI-SW/tree/main/LLM-examples/VLM
- `onnxruntime-vitisai` / `ryzenai-neo` PyPI 404 实证：https://pypi.org/pypi/onnxruntime-vitisai/json ；https://pypi.org/pypi/ryzenai-neo/json ；混装踩坑案例 https://github.com/amd/embedded-x86-ai/issues/6
- FastFlowLM（驱动 32.0.203.311+、XDNA2-only）：https://fastflowlm.com/docs/install_win （要点经 WebSearch 摘录）；https://fastflowlm.com/docs/install_lin

**备选 CPU 路径**
- ORT 线程/自旋配置：https://onnxruntime.ai/docs/performance/tune-performance/threading.html
- ORT MLAS AMD 相关 issue：https://github.com/microsoft/onnxruntime/issues/24432 （AVX-VNNI 与 Zen 5）；https://github.com/microsoft/onnxruntime/issues/24025 （AVX512-FP16 Intel-only）
- Phoronix Zen 5 AVX-512（含 ONNX Runtime 基准）：https://www.phoronix.com/review/amd-zen5-avx-512-9950x/6
- GGML CPU 后端 CMake 与 CPUID：https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/CMakeLists.txt ；https://github.com/ggml-org/llama.cpp/blob/master/ggml/CMakeLists.txt ；https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp

**未能获取项**：`https://docs.openvino.ai/2025/system-requirements.html`（404，改用当前版与 master rst）；Ryzen AI 1.9 捆绑 ORT 精确版本号（文档未写明，归入未核实项 #6）。
