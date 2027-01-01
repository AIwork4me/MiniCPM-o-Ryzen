# CPU_OPENVINO · CPU + OpenVINO 加速

状态：**NOT_TESTED**（Phase 5 待开始）。调研依据 [research/CPU_NPU_STACK.md](../../perf/m02/research/CPU_NPU_STACK.md)。

## 0. 本机现状（2026-01-02 实测）

CPU 暴露 AVX2/FMA/AVX-512F/AVX-VNNI/BMI/LZCNT/POPCNT/AES；系统 Python 3.13 未装 OpenVINO；有 onnxruntime 1.27.0、torch 2.12.0+rocm7.14.0、numpy 2.1.0。任何新依赖装到项目私有环境（`.local/m02/venv-*`），不污染系统。

## 1. 研究对象

首选 APM（音频编码器，GPU 上 ≈140 ms/单元）；第二候选 Token2Wav DiT；第三候选视觉预处理、音频投影、声码器等。

## 2. OpenVINO 审计顺序

安装验证 → `available_devices` → CPU 设备名 → `SUPPORTED_PROPERTIES` → `query_model` → `compile_model` → 实际 `EXECUTION_DEVICES` → 实际精度 → Performance Counter → CPU ISA 路径 → 线程使用 → CPU 利用率 → 内存带宽。OpenVINO 官方清单只列 Intel，Ryzen 上的可用性必须靠实际编译与推理证明；若不可用，保留错误、复现方法与原因，继续 ONNX Runtime CPU / GGML CPU / oneDNN / 原生 SIMD。

## 3. 对照组

| 编号 | 内容 |
| --- | --- |
| C00 | 现有 HIP GPU APM（基线） |
| C01 | GGML CPU APM（`OMNI_APM_CPU=1`） |
| C02 | ONNX Runtime CPU APM |
| C03 | OpenVINO FP32 |
| C04 | OpenVINO BF16 |
| C05 | OpenVINO INT8 |
| C06 | OpenVINO 混合精度 |

OpenVINO 优化项：LATENCY hint、`NUM_STREAMS=1`、异步 Infer Request、请求复用、编译缓存、固定形状、buffer 复用、CPU pinning、线程数。线程 {2,4,6,8,12,16} 各测；SMT 开启时的竞争单独记录；避免占满 CPU 饿死 HIP 提交线程、音频线程、视频线程与 GUI。

## 4. APM 语义红线

16 kHz 输入、80 Mel、块边界、首块 padding、流式上下文、位置嵌入、K/V cache、音频投影、pooling、历史音频状态、多会话 reset、打断后状态处理，以当前 OpenBMB 上游 `tools/omni/audition.cpp` 为准。测试矩阵：首块、连续 90 s、长静音、语音/静音切换、插话、缓存边界、重复重连、多会话、跨会话隔离。比较 CPU 独立运行与 GPU 正忙于主模型时的实际性能；最终以整体对话延迟与吞吐决定分工。

## 5. 结果（待填）

每条进入账本；本文保留采纳/否决摘要（线程数、精度、ms、质量、证据路径）。
