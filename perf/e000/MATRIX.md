# E000 · Windows 原生 HIP 实验矩阵（8060S / ROCm 10.2.0）

记录每个对照的实际配置、结果与证据位置。机器可读摘要在 [evidence/](evidence/)；原始日志、输入、dump 和 DLL 留在本机 `.local/perf/e000/runs/`。结论只用实机运行说话：`PASS` 指客户端收到 `session.closed`（replay 为 `transport completed`）且进程仍存活；`CRASH` 指第二次机会异常被 [run_e000.py](run_e000.py) 的外部调试器记录。

## 被测对象

| 项 | 值 |
| --- | --- |
| 引擎 | OpenBMB/llama.cpp-omni `de250a94` + `perf/windows-compat.patch`（sha256 `98acd0c1…`） |
| 基线二进制 hip-base | `llama-omni-server.exe` sha256 `b2b29ed8e2e9…`，75,783,680 B，`GGML_HIP_GRAPHS=ON`，gfx1151 |
| SDK | therock-dist-windows-gfx1151-10.2.0（clang 24.0.0git，hipconfig 7.17.26434） |
| 固定环境 | `OMNI_O5_REQUIRE_PROMPT_CACHE=1`、`OMNI_O5_EAGER_PCM=1`，PATH 前置 SDK `bin`、`lib/llvm/bin`，`HIP_DEVICE_LIB_PATH` 指向 SDK bitcode；其余厂商前缀变量全部清除后再按实验显式写入 |
| 端口 / PID | 19195，连接前核对监听 PID 与服务进程一致（见 result.json `listener_pids`） |
| 输入 | `001-backpack-main`（24 单元，0000/0001 为静音），参考音 `default_ref_audio.wav` sha256 `cb8f06ba…` |

## 运行库组合

| 代号 | amdhip64_7 | rocm_kpack | comgr | rocBLAS / hipBLAS | 来源 |
| --- | --- | --- | --- | --- | --- |
| R0（现状） | System32 `10.0.3661.0` sha256 `80adba60…` | 未加载 | System32 `amd_comgr_3.dll` | SDK `5.8.0.0` / `3.8.0.0`（PATH） | exe 旁无 DLL |
| R1 | app 目录 `10.0.3686.0` sha256 `e188dd10…` | app 目录 sha256 `d4d60c4f…` | app 目录 `amd_comgr.dll 3.5.0.0` sha256 `290b0f58…` | SDK（PATH）sha256 `7b3a7f92…` / `9a49cf5c…` | 三份 DLL 从同一 SDK 复制到私有目录，exe 字节不变 |

依赖核对（`llvm-objdump -p`）：SDK `amdhip64_7.dll` 导入 `rocm_kpack.dll`；`rocblas.dll` 导入 `amdhip64_7.dll` 与 `libhipblaslt.dll`；`hipblas.dll` 导入 `rocsolver.dll`、`rocblas.dll`；`libomp140.x86_64.dll` 只在 System32（`5.0.2014.926`）。R0 的实际加载是 System32 HIP 运行库 + SDK rocBLAS 的混用。

## 结果矩阵（同一二进制 hip-base，`MTMD_BACKEND_DEVICE=ROCm0`）

| 阶段 | R0 | R1 | 说明 |
| --- | --- | --- | --- |
| S0 init-text（仅文本初始化） | **CRASH `0xC0000005` 读 `0x0`** | PASS | R0 故障点 `amdhip64_7.dll+0x218c4`，调用链 `hipLaunchKernel` ← `rocblas_internal_gemm_template<float>` ← `rocblas_sgemm` ← `hipblasSgemm` ← 服务端首个 GEMM（`[fc-sys] flush 102 tokens`）。客户端最后事件 `sent.session.init` |
| S1 init（含系统参考音频） | — | PASS | `session.created` 后保持 5 s 正常关闭 |
| S2 audio（1 s 音频，无图） | — | PASS | `unit.started` → `unit.committed` |
| S3 omni（同一秒音频 + 原 JPEG） | — | PASS | VPM ∥ APM 并发路径正常 |
| S4 完整 24 单元回放 | — | PASS（传输） | 24/24 提交，12 个非静音 PCM 块，7 次工具调用，进程存活 |

对照补充：R1 若把 `rocblas.dll` 也复制到 exe 旁，rocBLAS 因找不到 `rocblas/library/TensileLibrary.dat` 直接 `rocblas_abort`（`0xC0000409`），说明 rocBLAS 本体无问题且需保留在 SDK 目录。

证据：[evidence/r0-r1-hip-base.json](evidence/r0-r1-hip-base.json)（含每阶段加载模块的路径类别、版本、SHA256 与崩溃栈）。

## 已由实验确认

1. 访问违例根因是 **HIP 运行库混用**：Windows 加载顺序让 System32 的驱动版 `amdhip64_7.dll`（10.0.3661.0）先于 PATH，SDK 10.2 的 rocBLAS 经它发射 kernel 时空指针解引用。仅把同一 SDK 的 `amdhip64_7.dll`、`rocm_kpack.dll`、`amd_comgr.dll` 放到 exe 旁，同一二进制、同一输入即从 S0 崩溃变为 S0–S4 全部通过。
2. 失败发生在系统预填充的首个 LLM GEMM，早于任何编码器执行；`/health 200` 不反映该阶段。
3. 不钉 `MTMD_BACKEND_DEVICE` 时（原始 B0）另有独立失败：APM 权重回落 CPU 后 `ggml-backend.cpp:1254 GGML_ASSERT(*cur_backend_id != -1)`。

## 已排除（针对本次访问违例）

- APM/VPM `std::async` 并发：S0 不运行编码器即崩溃；R1 下 S3 并发通过。
- Flash-Attention、HIP Graph 捕获：通过的组合中两者均保持默认开启。
- 端口冲突、PID 错配：每轮监听 PID 与服务进程一致。

## 待验证

- `audio-6da8aec9.patch`（不与旧 apm-igpu 叠加）能否让自动选择命中 IGPU，从而无需 `MTMD_BACKEND_DEVICE`；CPU 调度断言是否消失。
- 冷启动时间：`session.created` 距 `session.init` 40–103 s（模型加载 + 系统预填充），需分解。
- 吞吐：每单元 `generate_ms` P50≈3.1 s，大于 1 s 节拍导致排队累积（第 11 单元 `start_ms`≈40 s）。LLM 解码约 235–380 ms/token 是性能阶段首要热点。
- 工具回执：模型输出 `<function name="seen"><param name="item">card</param>`（按动作命名），而作品清单定义的是 `packing_update` + `action` 枚举，服务端报 `no tool definition matched function name: seen`，7/7 被拒。属提示词/清单约定问题，不是运行库。
- 上游协议：`response.unit.metrics.unit_index` 比提交序号落后 1，且首单元无 metrics；客户端现按 `input_id` 关联并记录 `metrics_unit_index_mismatch`。
- TTS/Token2Wav 已产生非静音音频块，语音内容质量未核。
- 连续三次冷启动、关闭诊断插桩后的复验尚未执行。

## 复现

在 PERF 工作树根目录、加载 MSVC x64 环境的 PowerShell 中执行；每行独立冷启动。

```powershell
python -c "import perf_ryzen as p; from pathlib import Path; p.write(Path('.local/perf/e000/packet-001.json'), p.fixture(Path('.local/fixtures/001-backpack-main')))"
python perf/e000/run_e000.py init-text --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R0 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --set OMNI_FC_TRACE=1 --label S0-init-text-R0-base
python perf/e000/run_e000.py init-text --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R1 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --set OMNI_FC_TRACE=1 --label S0-init-text-R1-base
python perf/e000/run_e000.py init     --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R1 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --set OMNI_FC_TRACE=1 --label S1-init-R1-base
python perf/e000/run_e000.py audio    --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R1 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --set OMNI_FC_TRACE=1 --packet .local/perf/e000/packet-001.json --label S2-audio-R1-base
python perf/e000/run_e000.py omni     --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R1 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --set OMNI_FC_TRACE=1 --packet .local/perf/e000/packet-001.json --label S3-omni-R1-base
python perf/e000/run_e000.py replay   --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R1 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --packet .local/perf/e000/packet-001.json --work 001-backpack --warmup 0 --repeats 1 --label S4-replay-R1-base
python perf/e000/collect.py perf/e000/evidence/r0-r1-hip-base.json .local/perf/e000/runs/*-S0-* .local/perf/e000/runs/*-S1-* .local/perf/e000/runs/*-S2-* .local/perf/e000/runs/*-S3-* .local/perf/e000/runs/*-S4-*
```

`--dry-run` 只打印最终子进程环境与运行库身份，不启动进程；`--runtime R1` 首次使用会把 DLL 复制到 `.local/perf/e000/rt/R1-<exe 前缀>` 并记录 SHA256，不改 System32 或全局环境。
