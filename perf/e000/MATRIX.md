# E000 · Windows 原生 HIP 实验矩阵（8060S / ROCm 10.2.0）

记录每个对照的实际配置、结果与证据位置。机器可读摘要在 [evidence/](evidence/)；原始日志、输入、dump、WAV 和 DLL 留在本机 `.local/perf/e000/runs/`。结论只用实机运行说话：`PASS` 指客户端收到 `session.closed`（replay 为 `transport completed`）且进程仍存活；`CRASH` 指第二次机会异常被 [run_e000.py](run_e000.py) 的外部调试器记录。

**计时规则**：外部调试器（`--debug`）会让该进程的 GPU 阶段慢约 7 倍（同一 S1：omni_init 8.6 s→1.0 s，系统预填充 38 s→5.2 s），只能用来抓崩溃现场；所有时间数据都来自不带 `--debug`、不带 `OMNI_FC_TRACE` 的运行，且机器上没有并行构建。

## 被测对象

| 项 | 值 |
| --- | --- |
| 引擎 | OpenBMB/llama.cpp-omni `de250a94` + `perf/windows-compat.patch`（sha256 `98acd0c1…`） |
| hip-base（原始 B0 二进制） | sha256 `b2b29ed8…`，75,783,680 B |
| hip-apm-fix（**B0-fixed**） | 兼容补丁 + [audio-6da8aec9.patch](audio-6da8aec9.patch)（sha256 `984fcd7f…`，上游 OpenBMB 6da8aec9 "fix audio encoder conv on CPU and add IGPU backend fallback"），exe sha256 `675b7234…` |
| 构建选项 | `GGML_HIP_GRAPHS=ON`，`GPU_TARGETS=gfx1151`，Release，THE ROCK clang 24.0.0git |
| 固定环境 | `OMNI_O5_REQUIRE_PROMPT_CACHE=1`、`OMNI_O5_EAGER_PCM=1`，PATH 前置 SDK `bin`、`lib/llvm/bin`，`HIP_DEVICE_LIB_PATH` 指向 SDK bitcode；其余厂商前缀变量全部清除后再按实验显式写入 |
| 端口 / PID | 19195，连接前核对监听 PID 与服务进程一致（result.json `listener_pids`） |
| 输入 | `001-backpack-main`（24 单元，0000/0001 为静音，JPEG 30,073 B）、`002-speed-main`（19 单元），参考音 `default_ref_audio.wav` sha256 `cb8f06ba…` |

## 运行库组合

| 代号 | amdhip64_7 | rocm_kpack | comgr | rocBLAS / hipBLAS | 来源 |
| --- | --- | --- | --- | --- | --- |
| R0（现状） | System32 `10.0.3661.0` sha256 `80adba60…` | 未加载 | System32 `amd_comgr_3.dll` | SDK `5.8.0.0` / `3.8.0.0`（PATH） | exe 旁无 DLL |
| R1 | app 目录 `10.0.3686.0` sha256 `e188dd10…` | app 目录 sha256 `d4d60c4f…` | app 目录 `amd_comgr.dll 3.5.0.0` sha256 `290b0f58…` | SDK（PATH）sha256 `7b3a7f92…` / `9a49cf5c…` | 三份 DLL 从同一 SDK 复制到私有目录，exe 字节不变 |

依赖核对（`llvm-objdump -p`）：SDK `amdhip64_7.dll` 导入 `rocm_kpack.dll`；`rocblas.dll` 导入 `amdhip64_7.dll` 与 `libhipblaslt.dll`；`hipblas.dll` 导入 `rocsolver.dll`、`rocblas.dll`；`libomp140.x86_64.dll` 只在 System32（`5.0.2014.926`）。R0 的实际加载是 System32 HIP 运行库 + SDK rocBLAS 的混用。

## 结果矩阵

| 阶段 / 实验 | 二进制 | 运行库 | 开关 | 结果 | 证据 |
| --- | --- | --- | --- | --- | --- |
| S0 init-text | hip-base | R0 | MTMD=ROCm0 | **CRASH `0xC0000005` 读 `0x0`** | `amdhip64_7.dll+0x218c4`，栈 `hipLaunchKernel` ← `rocblas_internal_gemm_template<float>` ← `rocblas_sgemm` ← `hipblasSgemm` ← 系统预填充首个 GEMM；最后事件 `sent.session.init` |
| S0 init-text | hip-base | R1 | MTMD=ROCm0 | PASS | [r0-r1](evidence/r0-r1-hip-base.json) |
| S1 init / S2 audio / S3 omni | hip-base | R1 | MTMD=ROCm0 | PASS ×3 | 同上 |
| S4 24 单元回放 | hip-base | R1 | MTMD=ROCm0 | PASS（传输） | 同上（带调试器，不计时间） |
| S1 init | hip-apm-fix | R1 | **无**（自动选择） | PASS，`audition_ctx: CLIP using ROCm0 backend`，断言消失 | [b0-fixed](evidence/b0-fixed.json) |
| S3 omni | hip-apm-fix | R1 | 无 | PASS | 同上 |
| S1 init | hip-apm-fix | R1 | `OMNI_APM_CPU=1` | PASS，`CLIP using CPU backend`，Conv1D CPU 调度断言消失 | 同上 |
| 冷启动 ×3（S1） | hip-apm-fix | R1 | 无 | PASS ×3，`session.created` 41.8 / 45.0 / 45.2 s | 同上 |
| S2 audio / S3 omni | hip-apm-fix | R1 | 无 | PASS ×2 | 同上 |
| 回放 001-backpack | hip-apm-fix | R1 | 无 | PASS：24/24 提交，4 个非静音 PCM 块，**工具 5 次调用 5 次有效回执** | 同上 |
| 回放 002-speed | hip-apm-fix | R1 | 无 | PASS：19/19，11 个非静音块，**3/3 工具有效回执**（参数 60/30/3、60/30/2、60/20/2） | 同上 |
| S3 omni | hip-apm-fix | R1 | `OMNI_O5_VPM_FLASH_ATTN=0` | PASS；日志变为 `flash attention: off`，仍走 `packed vision attention: grouped`；VPM 362→406 ms，spoken 3 token 1259→1275 ms | 同上 |
| S3 omni | hip-apm-fix | R1 | `GGML_CUDA_DISABLE_GRAPHS=1` | PASS；spoken 3 token 1239 ms（基线 1259），prefill 29 ms（基线 44） | 同上 |
| op-trace 剖析 | hip-trace（旧插桩） | R1 | MTMD=ROCm0, OP_TRACE | CRASH `0xC0000409` 于首个用户单元：`hipEventRecord invalid resource handle` | 插桩自身竞态，见下 |

| 长稳：002-speed 连续 13 会话（1 预热 + 12 测量，同一进程 837 s） | hip-apm-fix | R1 | 无 | PASS：13/13 会话 19/19 提交，工具 36/36 有效回执，133 个非静音块，日志无 ROCm error/assert；`commit_ms` P50 16.3–17.7 s 无漂移（首 16301 → 末 17672 ms），`generate_ms` P50 ≈2.42 s 平稳；私有字节 27.6→28.4 GB，≈56 MB/会话缓慢增长 | [long-run-002](evidence/long-run-002.json) |

对照补充：R1 若把 `rocblas.dll` 也复制到 exe 旁，rocBLAS 因找不到 `rocblas/library/TensileLibrary.dat` 直接 `rocblas_abort`（`0xC0000409`），说明 rocBLAS 本体无问题且需保留在 SDK 目录。

## 已由实验确认

1. 访问违例根因是 **HIP 运行库混用**（R0）。仅把同一 SDK 的 `amdhip64_7.dll`、`rocm_kpack.dll`、`amd_comgr.dll` 放到 exe 旁，同一二进制、同一输入即从 S0 崩溃变为 S0–S4 全部通过。
2. 失败发生在系统预填充的首个 LLM GEMM，早于任何编码器执行；`/health 200` 不反映该阶段。
3. 不钉 `MTMD_BACKEND_DEVICE` 的独立失败（APM 权重回落 CPU → `ggml-backend.cpp:1254 GGML_ASSERT`）由上游 6da8aec9 修复：自动选择命中 IGPU，强制 CPU 也可调度。**B0-fixed = hip-apm-fix + R1，无需任何设备环境变量。**
4. 模型工具调用按动作命名（`<function name="seen">`）是作品提示词措辞所致；明确函数名后回执全部有效（001：5/5，002：3/3）。
5. 上游协议：`response.unit.metrics.unit_index` 比提交序号落后 1，首单元无 metrics（每次回放 issues 中 `metrics_unit_index_mismatch` 计数 = 单元数 − 1）。

## 性能剖析（op-trace 构建，R1，无调试器）

`hip-trace`（stock + `perf/op-trace.patch`，逐算子 HIP 事件）跑 S3，`optrace.csv` 给出一个用户单元的 GPU 时间：

| 片段 | GPU 时间 | 说明 |
| --- | --- | --- |
| 81 token 融合预填充 | ≈1027 ms | `MUL_MAT_ID`（MoE gate/up/down）≈700 ms，占 68%；其余注意力/线性注意力/稠密层 ≈330 ms。引擎 `[prof]` 的 prefill 值只是异步提交时间（≈20 ms），不代表 GPU 时间 |
| 首个解码步 | ≈131 ms（eager） | 本单元图属性变化后先走一次 eager |
| 重新捕获图 | ≈140 ms（CPU） | 捕获期间无算子事件 |
| 后续解码步 | ≈80–90 ms/步 | 931 个算子走图回放；MoE 解码只占 ≈8 ms/步 |
| 视觉 VPM | ≈315 ms | 与 APM（≈140 ms）并行 |

因此 "spoken 3 token ≈1.25 s" 主要是等待异步预填充完成 + eager 步 + 捕获，而不是三个 token 的解码本身。冷启动的 36 s 权重加载是 288 次大张量（20.3 GiB）同步 H2D 拷贝的 CPU 侧 28.3 s（≈0.72 GB/s），设备侧仅 ≈1 s。独立 HIP 探针：2 GiB D2D memcpy ≈48 ms（≈90 GB/s 双向流量），自定义 kernel 在 hipcc/clang 单文件构建下启动即崩（栈对齐），未得到读写 kernel 的 roofline。

单变量对照（hip-base + R1 + MTMD=ROCm0，同一 10 单元，各 1 次，无并行构建；[prof] 中位数）：

| 实验 | spoken ms | non-spoken ms | VPM / APM ms | TTS talker ms | 会话 s（含同冷启动） | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 基线 | 1365 | 311 | 318 / 184 | 834 | 79.4 | — |
| E1 `GGML_CUDA_FORCE_CUBLAS=ON`（hip-cublas） | 217（等待移入 prefill 1423） | 286 | 362 / 210 | 728 | 84.8 | **无收益**：prefill 变同步，每单元略差；MMQ 路径已优于 rocBLAS+反量化 |
| E2 `GGML_CUDA_GRAPH_OPT=1`（多流图优化） | 1213（−11%） | 246（−21%） | 291 / 179 | **2704（+225%）** | 72.8 | 解码更快但 TTS 慢 3 倍，损害首音延迟，不采纳 |
| E3 `apm-variants`（B0-fixed + HIP 变体键修复，R1，无开关） | 1207（−5.5%） | 227（−6%） | 277 / 171 | 649 | 68.9 | 与 B0-fixed 同轮（1277 / 242 / 841 / 69.2 s）相比，单元处理 started→committed 中位 1649→1602 ms，排队 send→commit 中位 7.1→7.2 s：**端到端无可测变化**（各 1 次） |

证据：[evidence/kernel-and-graph-toggles.json](evidence/kernel-and-graph-toggles.json)、[.prof.jsonl](evidence/kernel-and-graph-toggles.prof.jsonl)。

发现的上游 HIP 遗漏：O5 的"按图结构缓存 CUDA Graph"（`omni_o5_enable_cuda_graph_variants`）只查注册名 `CUDA`，HIP 构建的注册名是 `ROCm`，因此 HIP 上从未启用，每次图切换都要付一次 eager + 捕获。[hip-graph-variants.patch](hip-graph-variants.patch) 补上 `ROCm` 回退（3 行）；构建用例 `apm-variants` = B0-fixed + 该补丁。E3 对照显示修复后 spoken/non-spoken 中位略降但端到端无显著变化，每单元的 eager + 捕获开销并非主要来源（主要来源是 MoE 预填充 kernel）。补丁保留为可选，不并入 B0-fixed。

## 已排除（针对本次访问违例）

- APM/VPM `std::async` 并发：S0 不运行编码器即崩溃；R1 下 S3 并发通过。encoder-order 串行对照的前提（S2 过、S3 不过）未出现，故未构建。
- Flash-Attention、HIP Graph 捕获：通过的组合中两者均保持默认开启；单变量关闭也通过。
- 端口冲突、PID 错配：每轮监听 PID 与服务进程一致。
- 视觉旧路径：运行日志显示走 `vision_image_packed_encode`（`packed vision attention: grouped`），vision-708c31d7 针对的 `vision_image_encode_ggml` 未命中，未回移。

## 待验证 / 已知问题

- **进程级退出**：会话级 `session.closed` 正常。进程级 Ctrl+C 在本测试环境无法验证：harness 启动的子进程继承"忽略 Ctrl+C"属性，最小测试程序同样收不到 SIGINT（只有自行 `SetConsoleCtrlHandler(NULL, FALSE)` 的进程才能收到），不是引擎缺陷；runner 以 TerminateProcess 收尾，进程退出路径（`omni_free` 等）未被覆盖。
- **吞吐**：每单元 `generate_ms` P50 2.2–2.8 s（P95 4.8–6.5 s）> 1 s 节拍，排队累积（`commit_ms` P50 ≈21 s）。热点 = MoE 预填充 kernel（≈700 ms/单元，≈19 GB/s，相对 D2D memcpy ≈90 GB/s 的 roofline 有 4–5× 空间）与解码每步 ≈931 个 kernel 的发射延迟（≈85 ms/步，MoE 只占 8 ms）。两项都需要 kernel/图融合级改动，不在本阶段开关实验可达范围。
- **冷启动**：LLM 权重加载 ≈36 s（主机侧同步拷贝瓶颈）、其他初始化 ≈1 s、系统预填充 ≈5 s。
- TTS/Token2Wav：002 回放 11 段 24 kHz 音频共 12.36 s，RMS 0.059–0.109；语音内容质量未人工试听（WAV 留本机）。
- 长稳 14 分钟内无故障、延迟无漂移，但私有字节 ≈56 MB/会话缓慢增长，需更长运行判断是否泄漏；projector-igpu 单变量尚未在干净机器复测；打断延迟与首音延迟尚未按验收口径测量。
- op-trace 插桩竞态已修（见上），trace 构建可正常运行；探针 kernel 启动崩溃未解。

## 复现

在 PERF 工作树根目录、加载 MSVC x64 环境的 PowerShell 中执行；每行独立冷启动。

```powershell
python -c "import perf_ryzen as p; from pathlib import Path; p.write(Path('.local/perf/e000/packet-001.json'), p.fixture(Path('.local/fixtures/001-backpack-main')))"
python perf_ryzen.py build --sdk $Sdk --case apm-fix
$B = '--bin .local/perf/hip-apm-fix --src .local/perf/src-apm-fix --runtime R1'
python perf/e000/run_e000.py init  $B --label B0F-cold1-init                       # 冷启动 ×3
python perf/e000/run_e000.py audio $B --packet .local/perf/e000/packet-001.json --label B0F-audio
python perf/e000/run_e000.py omni  $B --packet .local/perf/e000/packet-001.json --label B0F-omni
python perf/e000/run_e000.py replay $B --packet .local/perf/e000/packet-001.json --work 001-backpack --label B0F-replay-001
python perf/e000/run_e000.py omni  $B --set OMNI_O5_VPM_FLASH_ATTN=0 --packet .local/perf/e000/packet-001.json --label V1-omni-fa-off
python perf/e000/run_e000.py omni  $B --set GGML_CUDA_DISABLE_GRAPHS=1 --packet .local/perf/e000/packet-001.json --label G1-omni-graphs-off
python perf/e000/run_e000.py replay $B --packet .local/perf/e000/packet-002.json --work 002-speed --warmup 1 --repeats 12 --timeout 2400 --label LONG-002-x12   # 长稳 ≈14 min
# 访问违例复现（仅抓现场，计时不参考）
python perf/e000/run_e000.py init-text --bin .local/perf/hip-base --src .local/perf/src-compat --runtime R0 --debug --set MTMD_BACKEND_DEVICE=ROCm0 --label S0-init-text-R0-base
python perf/e000/collect.py perf/e000/evidence/b0-fixed.json .local/perf/e000/runs/*-B0F-*
```

`--dry-run` 只打印最终子进程环境与运行库身份，不启动进程；`--runtime R1` 首次使用会把 DLL 复制到 `.local/perf/e000/rt/R1-<exe 前缀>` 并记录 SHA256，不改 System32 或全局环境。
