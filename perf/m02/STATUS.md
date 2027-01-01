# M02 · STATUS

更新：2027-01-02（Phase 0 进行中）。分支 `perf/m02-ryzen-heterogeneous`（基于 PR #11 `f41062b`），工作树 `m02-perf`，Draft PR 见 GitHub。任务书 [M02-PERFORMANCE](../../missions/M02-PERFORMANCE.md)，需求 [PRD-M02](../../docs/PRD-M02.md)。

## 当前环境（实测，见 [environment.json](environment.json)）

- ASUS ProArt PX13 HN7306EA · Ryzen AI Max+ 395 16C/32T（AVX2/FMA/AVX-512F/AVX-VNNI）· 128 GB LPDDR5X-8000 · Radeon 8060S（gfx1151，驱动 32.0.22032.6002）· NPU Compute Accelerator（PCI 1022:17F0，驱动 32.0.20102.3930）。
- Windows 11 家庭版 26300，VBS 运行中，电源计划 Performance。
- HIP 工具链：THE ROCK ROCm 10.2（`.local/toolchain/rocm`，clang 24.0.0git，hipconfig 7.17.26434）；MSVC 14.44.35207（`C:\BuildTools`）；cmake 4.4.4 / ninja 1.13.2（miniconda）；node 24.16.0；Python 3.13.13。
- NPU 栈：Ryzen AI Software **1.7.1** 已安装（`C:\Program Files\RyzenAI\1.7.1`，wheels 为 cp312：onnxruntime_vitisai 1.23.3、onnxruntime_providers_ryzenai 0.11.1、amd_quark 0.11rc1、aianalyzer、vaitrace）；System32 `xrt_coreutil.dll 32.0.20102.3931`；Windows 自带 WinML AMD NPU EP 1.8 包。Python 侧有 onnxruntime 1.27.0、torch 2.12.0+rocm7.14.0，无 openvino。
- 模型：`upstream.json` 的 10 份权重 SHA256 全部一致（Q4_K_M 主权重 `20988ab7…`）。

## Golden Baseline（用户正在使用的版本，不得覆盖）

- 客户端：`m01-desktop-first` 工作树（PR #10 `db35d35`）的 `start-desktop.cmd` → `desktop_first.py`（PID 18536）→ 引擎 + `desktop-first.mjs`（admin 46300 / 网关 8066 / 演示台 8765）→ Chrome；原生 WinForms 客户端（PR #11 `f41062b`）经 `ws://127.0.0.1:46300/ws/interaction` 接同一桥接。
- 引擎：`.local\perf\e000\rt\R1-675b7234f250\llama-omni-server.exe`（sha256 `675b7234f250…`，75,784,704 B；源 de250a94 + windows-compat + audio-6da8aec9，numstat +132/−13），参数 `-m MiniCPM-o-5_5-Q4_K_M.gguf -ngl 99 -c 16384 -b 2048 -ub 512 --host 127.0.0.1 --port 19095`。
- 实际加载：exe 旁 `amdhip64_7 10.0.3686.0`、`rocm_kpack`、`amd_comgr 3.5.0.0`；SDK 的 `rocblas 5.8.0.0`、`hipblas 3.8.0.0`、`libhipblaslt 1.5.0.0`、`rocsolver 3.38.0.0`；System32 `libomp140 5.0.2014.926`。私有内存 ≈28.2 GB。
- M02 的 B0 二进制与上表字节一致（runner 在自己的 `.local/perf/e000/rt/R1-675b7234f250` 重新暂存并校验 SHA256）。

## fc=true 审计结论

- `windows-native/Session.cs` 的 `session.start` 硬编码 `video=video, fc=true`；harness 的 smoke（`scripts/desktop-first.mjs`）同样硬编码 `fc:true`。**用户当前只能在工具双工下使用。**
- 上游 `o5-adapter` 已有会话级开关：`session.start.options.fc ?? true`；`fc=false` → `session.init` 不带 tools、`fc_duplex=false`，并旁路 one-in-flight ACK 队列（`AckQueue.bypassed`），不再因引擎慢于 1 s 而丢最旧单元。
- Desktop 路径实际发给引擎的 init（semantic-v5）：公共 `protocol_version:'5'`、`input_mode:'omni'`、`mode:'full_duplex'`、`generate_audio:true`、`tts_prompt_audio`、`config.decoding_policy:'constrained_decoding'`；fc=true 另有 `system.tools`、参考音文本+音频段、`config.non_spoken_scheduling:'quality'`；fc=false 则 `tools:[]` 并带 `system_prompt`/`voice{ref_audio_base64,tts_ref_audio_base64}` 兼容垫片。
- **与 E000 的差异**：E000 直连探针用 `config:{max_spoken_tokens:64, decode_mode:'argmax'}`，不是用户真实配置。M02 的 B0 一律按 Desktop 口径（`perf/m02/bench.mjs` 的 `desktopInit`）。

## 任务状态

| 项 | 状态 | 证据 |
| --- | --- | --- |
| 仓库/PR/分支审计 | 完成 | #5–#11 全部 OPEN DRAFT 未合并；链 main←#5←#8←#10←#11 |
| 保护 Golden Baseline | 完成 | 未触碰用户实例；指纹见上 |
| 独立工作区 + 私有 .local | 完成 | `m02-perf`（junction: models/toolchain；私有 engine 克隆） |
| 环境检测 | 完成 | `collect_env.py` → `environment.json` |
| fc 审计 | 完成 | 见上 |
| PRD / 任务书 | 完成 | `docs/PRD-M02.md`、`missions/M02-PERFORMANCE.md` |
| Mac 基准文档 | 完成（调研） | `docs/performance/MAC_BASELINE.md` |
| B0 两模式基线 | 进行中 | `perf/m02/run_bench.py`，证据 `.local/m02/runs/` |
| 上游 MoE PR / FastFlowLM / CPU-NPU 栈调研 | 进行中（子代理） | `perf/m02/research/` |
| 客户端模式选择（Video Chat / Video Agent） | 待做 | `windows-native/App.cs`、`Session.cs` |
| Phase 1–10 | 待做 | — |

## 验收 A–O

A NOT_TESTED（B0 进行中）· B NOT_TESTED · C NOT_TESTED · D NOT_TESTED · E NOT_TESTED · F NOT_TESTED · G NOT_TESTED · H NOT_TESTED · I NOT_TESTED · J NOT_TESTED · K NOT_TESTED · L NOT_TESTED · M 进行中（Draft PR）· N NOT_TESTED · O NOT_TESTED。

## 已发现问题

1. E000 的 B0 探针配置（argmax/64 token）与用户真实 Desktop 配置不同 → M02 用 Desktop 口径重测。
2. 桌面客户端 fc 固定开启；上游已支持 `fc=false`，但引擎每单元服务时间 >1 s 时 plain 模式会以排队延迟代替丢单元，仍需性能优化。
3. 采集时偶见 `WorkloadsSessionHost.exe`（Windows 自带 Workload/WinML 宿主）短暂占用一个 compute 引擎 ≈65%；正式计时前后用 `gpu_busy_before/after` 核对，异常轮次标 invalid。
4. VBS/Hypervisor 运行中（按要求不修改），作为固定环境条件记录。

## 下一项实验

1. B0：`002-speed-main` 与 `001-backpack-main`，`warm:agent,chat,agent` × ≥3 轮交替（同进程），记录 commit/start/generate/signal/TTS 与 plain 模式首 PCM/首信号。
2. Phase 1：`analyze_latency.py`（分位数 + 配对 Bootstrap）、`compare_results.py`、`generate_report.py`。
3. Phase 2 前置：MoE 运行时事实采集（专家负载分布、MMQ/MMVQ 命中）。
