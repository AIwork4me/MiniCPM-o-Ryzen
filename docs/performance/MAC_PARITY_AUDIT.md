# Mac M5 Pro 对照审计（M02.1 P0）

目的：把 Anionex/mac-inference-recipes（固定提交 `de75227`）的 M5 Pro 48GB 结果变成一个可以在本机复现的、口径清楚的参照。参照分两组：**RYZEN_NATIVE**（用户真实 Desktop 配置：001/002 素材、`max_slice_nums` 默认）与 **MAC_PARITY**（尽可能复现 Anionex 的模型、输入、参数、场景与计时边界）。近似项一律标注，不宣称严格同条件。

## 1. 原始数据独立复算

脚本 [perf/m02/mac_recompute.py](../../perf/m02/patches/../mac_recompute.py)，证据 [evidence/mac/m5-pro-48gb-recompute.json](../../perf/m02/evidence/mac/m5-pro-48gb-recompute.json)。输入：`benchmarks/results/m5-pro-48gb/measurements.json`（sha256 `eb4bfbb7…`），分位数 = 线性插值（numpy 默认，R type 7，与 Mac `scoring.pct → np.percentile` 相同）。**120/120 个数字与 Mac 已发布的 `aggregates.csv` 逐项一致**（commit / decision / VPM / APM / prefill / spoken / non-spoken / first_audio 的 P50/P95/P99，五个分组）。

| 数据集 | 会话 | 单元（视频/音频） | Commit P50/P95 | Decision P50/P95 | VPM P50 | APM P50 | Prefill P50/P95 | prefill tok/s | 首包 PCM P50/P95 | 视觉 token P50 | spoken P50 | non-spoken P50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fc_all（全部 fc=true） | 9 | 173（105/68） | 468.4 / 759.3 | 422.0 / 500.1 | 164.6 | 15.8 | 208.7 / 265.4 | 830 | 670.3 / 909.4 | 203 | 241.0 | 45.1 |
| **omni_fc（视频工具双工，主参照）** | 5 | 105（105/0） | **506.8 / 769.9** | **455.5 / 516.9** | **170.4** | **15.1** | **231.3 / 275.2** | 961 | **795.4 / 916.2** | 203 | 276.8 | 44.3 |
| omni_plain（视频普通双工） | 4 | 74（74/0） | 459.3 / 501.1 | 459.3 / 501.1 | 169.4 | 15.0 | 271.1 / 297.7 | 837 | 1592.5 / 1621.8 | 203 | – | – |
| paired_fc（回放型 fc，含音频） | 8 | 142（74/68） | 442.3 / 728.5 | 397.5 / 491.4 | 161.5 | 15.9 | 199.3 / 245.1 | 815 | 663.5 / **878.4** | 203 | 226.0 | 44.8 |

- 878.4472 ms 属于 `paired_fc` 子集（去掉 live 摄像头会话），不能与 omni_fc 的 916.2 混用。
- **Decode 67.513 tok/s（omni_fc）/ 69.4089（omni_plain）是 Mac 已发布的会话级中位数**，定义为主上下文（ctx=16384）单 token 批次 `tokens/us`（`stages.py tps('single')`），来自 native.log 的 `[model_perf]` 行；原始 measurements.json 不含这些行，**不可独立复算**，表中按已发布值引用。
- Mac 每帧输入 ≈224 token（23559/105），其中视觉 203。

## 2. 模型、量化、参数对照

| 项 | Mac（de75227） | Ryzen（当前） | 一致？ |
| --- | --- | --- | --- |
| 主模型 | `openbmb/MiniCPM-o-5_5-gguf` rev `2810853e`，`MiniCPM-o-5_5-Q4_K_M.gguf` sha256 `20988ab7…` | 同一文件，sha256 `20988ab7…`（`upstream.json`，账本 `model_sha256`） | **是（字节一致）** |
| 音频 / 视觉 / TTS / Token2Wav | 同仓库 `audio/`、`vision/`、`tts/`、`token2wav-gguf/`（F16 / 原 GGUF） | 同仓库、同 revision，10 份权重 sha256 全部核对 | **是** |
| 引擎 | OpenBMB/llama.cpp-omni **`7908efa4`**（2026-12-29）+ `patches/baseline-full.patch`（36 KB：Metal 竗口注意力、`OMNI_UNIT_PERF`/`OMNI_FC_TRACE`/`OMNI_BENCH_IDS` 打点）+ `demo.patch` | OpenBMB/llama.cpp-omni **`de250a94`**（2026-12-30，比 Mac 新）+ `perf/windows-compat.patch` + `audio-6da8aec9` | 否：差 1 天的引擎提交 + 平台补丁；Mac 的 7 个运行开关（`OMNI_SLICE_CAP=9`、`OMNI_O5_WINDOW_MODE=capacity`、`OMNI_O5_EAGER_PCM=1`、`OMNI_O5_AUDIO_GRACE_MS=120`、`OMNI_O5_REQUIRE_PROMPT_CACHE=1`、`LLAMA_MOE_NO_OWN_ALLOC=1`、`OMNI_TTS_RETRY_FIRST=1`）在 de250a94 中**全部存在**（引擎原生，非 Mac 补丁新增），RyzEN 当前均未设置 |
| 启动参数 | `-ngl 99 -c 16384 -b 2048 -ub 512 -t 4 --seed 123 --host 127.0.0.1 --port 19095` | `-ngl 99 -c 16384 -b 2048 -ub 512 --host 127.0.0.1 --port 19295`（线程数默认，无 `--seed`） | 否：**线程数 4 vs 默认 16**、**无固定 seed** |
| session.init（omni fc） | `fc_duplex=true, generate_audio=true, max_slice_nums=2`，system 两段提示 + 工具 `get_current_time`/`calculator`；**无** `protocol_version`、`decoding_policy`、`non_spoken_scheduling` | Desktop 口径：`protocol_version 5`、`decoding_policy constrained_decoding`、`non_spoken_scheduling quality`、工具 = 作品 manifest；**`max_slice_nums` 未设 → 引擎按 1 处理** | 否：**切片 2 vs 1**、采样策略、工具定义 |

## 3. 图像与视觉 token（已发现的口径差）

- 双方图像都是 **640×480 JPEG**。
- Mac：`max_slice_nums=2` → 每帧 **203** 个视觉 token（缩略图 64 + 2 切片 139）。Ryzen：`max_slice_nums` 缺省，引擎日志 `vision_set_max_slice_nums: max_slice_nums_override set to 1`，metrics `vision_tokens=64`。
- 结论：**RYZEN_NATIVE 的视觉输入只有 Mac 的 1/3**（质量口径更低）；MAC_PARITY 必须在 `session.init` 里显式带 `max_slice_nums: 2`，并在报告中与 RYZEN_NATIVE 分开。Desktop 客户端本身不发该字段，所以产品默认仍是 64 token——这是一个产品层面的取舍点（更高质量 = 更多视觉 token = 更多 VPM/预填充时间），需要用户决定。

## 4. 输入媒体

- Mac 的场景（`sessions.json`）：`active`、`hello`、`math`、`math2`、`reason`、`screen`、`story`、`time`（回放型：仓库内 3 张 640×480 图片 `card.jpg`/`other.jpg`/`signal.jpg` + 由 voxcpm TTS 从文本 span 合成的提问音频）与 `live`（OmniLiveAct 数据集，31 帧 + TTS 问题，文件只以 sha256 记录在 `reference-hashes.json`）。
- 本机拥有：3 张图片（已取回 `.local/m02/ref/mac/`，可逐字节核对）。**不具备**：Mac 的提问音频 WAV（由 voxcpm 在 Mac 端生成，未入库）与 OmniLiveAct 帧集。
- 因此 MAC_PARITY 只能是**近似对照**：图片与提示词/工具定义精确复现，音频用本机合成素材（相同文本、不同 TTS）替代，并在结果中标注 `audio_approx=true`。禁止据此宣称"严格同条件胜出"。

## 5. 计时边界对照

| Mac 字段 | 定义（scoring.py / stages.py） | Ryzen 对应 | 差异 |
| --- | --- | --- | --- |
| `commit_ms` | 帧发出 → `response.unit.committed` | `commit_ms`（bench.mjs） | 相同 |
| `decision_ms` | 帧发出 → 首个非 forced 模型 token | 无直接对应（有 `start_ms` = 发出 → started） | 需在客户端补 decision 时间戳 |
| `vpm_ms` / `apm_ms` | 引擎日志 `encoder ... VPM= APM=` | 同一日志行 | 相同 |
| `prompt_sync_us` | 主上下文预填充提交 → 完成的设备同步时间（`[model_perf]`） | 引擎 `[prof] llm prefill (fused) ms=` **只是主机入队时间**（见 GPU_OPTIMIZATION §6.3），真实 GPU 时间落在下一段 | **不同**：归因构建用 `OMNI_ATTRIB_SYNC=1` 补设备同步 |
| `decode_tps` | 主上下文单 token 批次 tokens/us | 无 | Decode 专项（Phase 3）需按同一定义测量 |
| `first_ms`（首包 PCM） | 音频轮开始 → 首个 PCM 块 | `pcm_ms`（发出 → 首 PCM 块） | 近似相同 |

## 6. 可迁移到 Windows 的通用优化（源码差异审计结论）

Mac 补丁本身只有平台相关内容（Metal 窗口注意力、CoreML 导出、打点），**没有可迁移的通用计算优化**。Mac 更快来自：Metal 上 tuned 的 MoE/MMQ 路径、ANE/MPS 上更快的 VPM、APM 15 ms（我们 HIP 上 204–250 ms）、以及 `-t 4`。值得在 Ryzen 上验证的等价开关（引擎原生，Ryzen 未设）：

1. `-t 4`（Mac 线程数）vs 默认 16 线程 —— 对 HIP 后端 CPU 线程过多可能造成调度抖动；做 A/B。
2. `OMNI_O5_REQUIRE_PROMPT_CACHE=1`、`OMNI_O5_EAGER_PCM=1`、`OMNI_O5_AUDIO_GRACE_MS=120`、`OMNI_O5_WINDOW_MODE=capacity` —— 逐个 A/B（`perf_ryzen.TOGGLES` 已含前两者）。
3. `--seed 123` —— 固定采样轨迹，让 A/B 的输出 token 数可比。

## 7. MAC_PARITY 测试集定义（待实现）

- 素材：Mac 三张图片按 `omniliveact.json`/`sessions.json` 的 `math-fc`、`screen-fc`、`active-fc` 帧序；音频 = 本机合成（同文本），标注近似。
- init：`max_slice_nums=2`，Mac 的 system 提示与两个工具（`get_current_time` 需本地实现、`calculator` 需本地实现）。
- 引擎参数：`-t 4 --seed 123` 与默认两组都测。
- 报告：Commit / Decision / VPM / APM / Prefill（设备同步）/ 首包 PCM / 视觉 token 数 / decode tok/s（主上下文单 token），与 §1 的 omni_fc 行并列；每行注明 audio_approx 与引擎提交差异。

## 8. FastFlowLM 路径 A 结论（Phase 4）

`ROCm/FastFlowLM@6dd0cbc` 的 `flm-dev-kit/FLM_DLL/detail/minicpm_v_4_7_moe_npu` 含完整视觉塔（`image/vision_tower.cpp`、NPU 专用 attention/mm kernel、mrope），但其 README 要求 **NPU 驱动 ≥ 32.0.203.311，"更早版本不再支持"**；本机驱动 32.0.20102.3930。按任务书不升级系统驱动 → 路径 A **BLOCKED（驱动）**，且 FLM 使用自有权重格式（不能直接喂原始 GGUF）。进入路径 B：GGUF → PyTorch（复用 `tools/omni/convert/convert_o5_vit_coreml.py` 的 `read_gguf` + `ViT`）→ ONNX → VitisAI EP。
